#!/usr/bin/env python3
"""Record the XIAO stream to disk with per-frame capture times (e.g. around a StampFly flight).

    .venv/bin/python host/tools/record.py <out dir> [--dev <XIAO IP>] [--preset vga] [--seconds 0]

Finds the XIAO by its hello broadcast unless --dev is given (once a host has controlled it, it stops broadcasting
until it reboots), sets the preset, syncs the clocks (60 pings), streams until SIGINT/SIGTERM (or --seconds), stops
the stream and syncs again (60 pings, so the fit spans the recording and estimates drift). Writes into <out dir>:
xiao.mjpeg, xiao.raw.tsv (xcam/record.py), xiao.frames.tsv (wall-clock seconds per frame),
xiao.events.jsonl (incomplete frames), xiao.clock.jsonl (pings) and xiao.meta.json. Prints "== streaming ==" on the
first frame and "== done ==" at the end. --forward host:port also hands each frame to a live consumer on that port
(xcam.forward), since only one process can bind the stream port. Exits 1 if no frame arrived.
"""
import argparse
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam.net import iface_ip  # noqa: E402
from xcam.control import ClockSync, Device, discover  # noqa: E402
from xcam.forward import CaptureClock, Forwarder  # noqa: E402
from xcam.health import RxReporter, camera_status  # noqa: E402
from xcam.proto import CTRL_PORT, HELLO_PORT, STREAM_PORT  # noqa: E402
from xcam.receivers import UdpXcReceiver  # noqa: E402
from xcam.record import FrameLog, write_frames_tsv  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from viewer import PRESETS  # noqa: E402


capture = CaptureClock()


def mono_to_wall_ns():
    return time.time_ns() - time.monotonic_ns()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--dev", default=os.environ.get("XCAM_DEV", ""), help="XIAO IP; empty = wait for its hello")
    ap.add_argument("--find-timeout", type=float, default=30.0, help="[s] to wait for the hello broadcast")
    ap.add_argument("--iface", default="", help="receive only on this interface (Linux); empty = all")
    ap.add_argument("--preset", default="vga", choices=sorted(PRESETS))
    ap.add_argument("--seconds", type=float, default=0, help="0 = until SIGINT/SIGTERM")
    ap.add_argument("--passive", action="store_true",
                    help="only listen: the XIAO streams by itself from boot (fw 0.6.0 'save'). Nothing is sent to it"
                         " except clock pings, once its hello broadcast gives the address; it is never stopped")
    ap.add_argument("--forward", default="", help="host:port: also send each complete frame there (xcam.forward),"
                    " for a live consumer (one process only can bind the stream port). More after commas: host:port,host:port")
    a = ap.parse_args()

    a.fwd = Forwarder(a.forward) if a.forward else None
    quit_ = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: quit_.set())
    signal.signal(signal.SIGINT, lambda *_: quit_.set())
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / "xiao"
    bind_ip = iface_ip(a.iface)
    meta = {"preset": a.preset, "settings": PRESETS[a.preset], "bind_ip": bind_ip,
            "mono_to_wall_ns_start": mono_to_wall_ns()}

    if a.passive:
        return passive(a, stem, bind_ip, meta, quit_)
    ip = a.dev
    if not ip:
        print(f"waiting up to {a.find_timeout:.0f} s for the XIAO hello", flush=True)
        hello = discover(timeout=a.find_timeout)
        ip = hello["ip"]
        meta["hello"] = hello
    meta["ip"] = ip
    dev = Device(ip, bind_ip=bind_ip)
    dev.set(mode="stop")
    dev.cmd("defaults", timeout=10)
    meta["info"] = dev.info()
    kv = dict(s.split("=", 1) for s in PRESETS[a.preset].split())
    mode = kv.pop("mode")
    dev.set(**kv)
    dev.set(dst=bind_ip, port=STREAM_PORT)
    print(f"xiao {ip} fw {meta['info'].get('fw', '?')} preset {a.preset}", flush=True)

    clog = open(f"{stem}.clock.jsonl", "w")
    sync = ClockSync(dev, log=clog)
    got = sync.collect(60, max_misses=5)
    clog.flush()
    print(f"clock sync: {got}/60 pings answered", flush=True)
    if got < 10:
        raise SystemExit(f"the XIAO answers too few pings ({got}): not recording")
    # if the recorder is killed, the pre-stream pings and the start time are still on disk
    Path(f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))

    frames, events, stop_rx = queue.Queue(), open(f"{stem}.events.jsonl", "w"), threading.Event()
    n_incomplete = [0]

    def on_event(e):
        n_incomplete[0] += e.get("ev") == "incomplete"
        events.write(json.dumps(e | {"t_mono_ns": time.monotonic_ns()}) + "\n")

    rx = UdpXcReceiver(bind_ip, STREAM_PORT)
    th = threading.Thread(target=rx.run, args=(stop_rx, frames.put, on_event), daemon=True)
    th.start()
    dev.set(mode=mode)
    t0 = time.monotonic()
    meta["t_stream_start_wall"] = time.time()

    log = FrameLog(stem)
    last_print, n_win, first_id, last_id = t0, 0, None, None
    try:
        while not quit_.is_set() and not (a.seconds and time.monotonic() - t0 >= a.seconds):
            try:
                f = frames.get(timeout=0.2)
            except queue.Empty:
                f = None
            if f is not None:
                if log.n == 0:
                    print("== streaming ==", flush=True)
                    first_id = f.frame_id
                log.write(f)
                if a.fwd:
                    a.fwd.send(capture.usual_arrival(f.t_vsync_us, time.time()), f.frame_id, f.data)
                last_id = f.frame_id
                n_win += 1
            now = time.monotonic()
            if now - last_print >= 5.0:
                print(f"{time.strftime('%H:%M:%S')} {n_win / (now - last_print):.1f} fps, {log.n} frames, "
                      f"{n_incomplete[0]} incomplete", flush=True)
                last_print, n_win = now, 0
    finally:
        meta["t_stream_stop_wall"] = time.time()
        try:
            dev.cmd("set mode=stop", retries=2, timeout=2)
        except Exception as e:  # the files must still be closed if the XIAO has gone (battery pulled)
            print("stop failed:", e, file=sys.stderr)
            meta["stop_error"] = str(e)
        stop_rx.set()
        th.join(1)
        while not frames.empty():
            f = frames.get_nowait()
            log.write(f)
            last_id = f.frame_id
        log.close()
        events.close()
        sync.collect(60, max_misses=3)  # XIAO gone (battery pulled): give up in ~3 s, not 60
        clog.close()
        try:
            fit = sync.fit()
        except Exception as e:  # e.g. the XIAO lost power before the second sync
            fit = None
            meta["clock_error"] = str(e)
        meta["clock"] = fit
        meta["mono_to_wall_ns_end"] = mono_to_wall_ns()
        write_frames_tsv(f"{stem}.raw.tsv", f"{stem}.frames.tsv", fit, meta["mono_to_wall_ns_start"])
        span = 0 if first_id is None else last_id - first_id + 1
        meta |= {"frames": log.n, "frame_id_span": span, "incomplete": n_incomplete[0],
                 "rx_pkts": rx.pkts, "rx_bytes": rx.bytes}
        Path(f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps({k: meta[k] for k in ("ip", "preset", "frames", "frame_id_span", "incomplete")}
                         | {"clock_bound_us": None if fit is None else round(fit["bound_us"], 1)}), flush=True)
        print("== done ==", flush=True)
    sys.exit(0 if log.n else 1)


def passive(a, stem, bind_ip, meta, quit_):
    """Listen for frames and hellos; ping for the clock in the background once the address is known."""
    frames, events, stop = queue.Queue(), open(f"{stem}.events.jsonl", "w"), threading.Event()
    n_incomplete, hellos = [0], open(f"{stem}.hello.jsonl", "w")
    clog = open(f"{stem}.clock.jsonl", "w")
    state = {"sync": None, "ip": a.dev or None}

    def on_event(e):
        n_incomplete[0] += e.get("ev") == "incomplete"
        events.write(json.dumps(e | {"t_mono_ns": time.monotonic_ns()}) + "\n")
        if e.get("ev") == "sender_restart":
            h = state.get("hello") or {}
            print(f"  XIAO RESTARTED (frame ids start again; reset reason in its hello: {h.get('reset', '?')}, "
                  "9 = brownout: its supply dipped)", flush=True)

    def start_sync(ip):
        state["ip"] = ip
        sync = ClockSync(Device(ip, bind_ip=bind_ip, timeout=0.5), period_s=0.2, log=clog)
        sync.start()
        state["sync"] = sync
        print(f"xiao {ip}: clock pings started", flush=True)

    def listen_hello():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", HELLO_PORT))
        sock.settimeout(0.5)
        while not stop.is_set():
            try:
                h = json.loads(sock.recv(8192))
            except (socket.timeout, ValueError):
                continue
            hellos.write(json.dumps(h | {"t_mono_ns": time.monotonic_ns()}) + "\n")
            state["hello"] = h
            if state["sync"] is None:
                start_sync(h["ip"])
        sock.close()

    rx = UdpXcReceiver(bind_ip, STREAM_PORT)
    threads = [threading.Thread(target=rx.run, args=(stop, frames.put, on_event), daemon=True),
               threading.Thread(target=listen_hello, daemon=True)]
    for t in threads:
        t.start()
    if state["ip"]:
        start_sync(state["ip"])
    Path(f"{stem}.meta.json").write_text(json.dumps(meta | {"passive": True}, indent=2))
    t0 = last_print = time.monotonic()
    meta["t_stream_start_wall"] = time.time()
    log, n_win, first_id, last_id = FrameLog(stem), 0, None, None
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind((bind_ip, 0))
    reporter = RxReporter(lambda b: state["ip"] and rx_sock.sendto(b, (state["ip"], CTRL_PORT)))
    print("listening", flush=True)
    try:
        while not quit_.is_set() and not (a.seconds and time.monotonic() - t0 >= a.seconds):
            try:
                f = frames.get(timeout=0.2)
            except queue.Empty:
                f = None
            if f is not None:
                if log.n == 0:
                    print("== streaming ==", flush=True)
                    first_id = f.frame_id
                log.write(f)
                if a.fwd:
                    a.fwd.send(capture.usual_arrival(f.t_vsync_us, time.time()), f.frame_id, f.data)
                last_id, n_win = f.frame_id, n_win + 1
            now = time.monotonic()
            reporter.tick(now, last_id)
            if now - last_print >= 5.0:
                print(f"{time.strftime('%H:%M:%S')} {n_win / (now - last_print):.1f} fps, {log.n} frames, "
                      f"{n_incomplete[0]} incomplete", flush=True)
                if n_win == 0:           # no frame in 5 s: say what the XIAO itself reports
                    print("  " + (camera_status(state.get("hello")) or "the XIAO reports a running camera and "
                          "stream: the frames do not reach this host (destination address, port 5104, firewall)"),
                          flush=True)
                last_print, n_win = now, 0
    finally:
        meta["t_stream_stop_wall"] = time.time()
        stop.set()
        for t in threads:
            t.join(1)
        while not frames.empty():
            f = frames.get_nowait()
            log.write(f)
            last_id = f.frame_id
        log.close()
        events.close()
        hellos.close()
        fit, sync = None, state["sync"]
        if sync:
            sync.stop()
            sync.collect(30, max_misses=3)  # quiet pings after the stream; gone at once if the battery is out
            try:
                fit = sync.fit()
            except Exception as e:
                meta["clock_error"] = str(e)
        else:
            meta["clock_error"] = "no address (no hello and no --dev): capture_time left empty"
        clog.close()
        meta |= {"ip": state["ip"], "clock": fit, "mono_to_wall_ns_end": mono_to_wall_ns()}
        write_frames_tsv(f"{stem}.raw.tsv", f"{stem}.frames.tsv", fit, meta["mono_to_wall_ns_start"])
        span = 0 if first_id is None else last_id - first_id + 1
        meta |= {"frames": log.n, "frame_id_span": span, "incomplete": n_incomplete[0], "rx_pkts": rx.pkts,
                 "rx_bytes": rx.bytes}
        if a.fwd:
            meta |= {"forwarded": a.fwd.sent, "forward_skipped": a.fwd.skipped}
        Path(f"{stem}.meta.json").write_text(json.dumps(meta | {"passive": True}, indent=2))
        print(json.dumps({k: meta[k] for k in ("ip", "frames", "frame_id_span", "incomplete")}
                         | {"clock_bound_us": None if fit is None else round(fit["bound_us"], 1)}), flush=True)
        print("== done ==", flush=True)
    sys.exit(0 if log.n else 1)


if __name__ == "__main__":
    main()
