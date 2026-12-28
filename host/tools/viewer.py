#!/usr/bin/env python3
"""Live viewer: receive the XIAO stream on this host and show it in a window (pygame).

    DISPLAY=:0 .venv/bin/python host/tools/viewer.py --dev <XIAO IP>

Uses the latest-frame handoff, so what is shown is the newest complete
frame. Close the window or press q / Esc to stop; the device is set back to mode=stop on exit.
"""
import argparse
import os
import signal
import socket
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam.health import RxReporter  # noqa: E402
from xcam.net import iface_ip  # noqa: E402
from xcam.control import Device  # noqa: E402
from xcam.proto import CTRL_PORT, STREAM_PORT  # noqa: E402
from xcam.receivers import LatestSlot, UdpXcReceiver  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

PRESETS = {
    "vga": "fs=640x480 q=8 xclk=20 pll=30,1,2,0,0,10 mode=udps agg=8192",
    "qvga": "fs=320x240 q=8 xclk=20 pll=30,1,2,0,0,10 mode=udps agg=0",
    "wide": "fs=640x360 q=8 xclk=20 pll=30,1,2,0,0,10 mode=udps agg=8192",
}


def keep_awake(stop, send, last_id, period=1.0):
    """Tell the XIAO once a second what has arrived. Without a word for 10 s it turns its camera off (firmware 0.7.0)."""
    reporter = RxReporter(send, period)
    while not stop.wait(period / 5):
        reporter.tick(time.monotonic(), last_id())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--iface", default="", help="receive only on this interface (Linux); empty = all")
    ap.add_argument("--preset", default="vga", choices=sorted(PRESETS))
    ap.add_argument("--scale", type=float, default=0, help="0 = fit to 80%% of the screen height")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--fb", default="", help="draw into this framebuffer (e.g. /dev/fb0) instead of a pygame window")
    a = ap.parse_args()

    bind_ip = iface_ip(a.iface)
    dev = Device(a.dev, bind_ip=bind_ip)
    dev.set(mode="stop")
    dev.cmd("defaults", timeout=10)
    kv = dict(s.split("=", 1) for s in PRESETS[a.preset].split())
    mode = kv.pop("mode")
    dev.set(**kv)
    dev.set(dst=bind_ip, port=STREAM_PORT)

    slot, stop = LatestSlot(), threading.Event()
    rx = UdpXcReceiver(bind_ip, STREAM_PORT)
    last = [None]

    def got(f):
        last[0] = f.frame_id
        slot.put(f)

    def say(b):
        try:
            out.sendto(b, (a.dev, CTRL_PORT))
        except OSError:                            # switched off, or out of reach for a moment
            pass
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    th = threading.Thread(target=rx.run, args=(stop, got, lambda e: None), daemon=True)
    th.start()
    threading.Thread(target=keep_awake, args=(stop, say, lambda: last[0]), daemon=True).start()
    dev.set(mode=mode)

    shown = [0]
    try:
        if a.fb:
            shown = run_fb(a, slot)
        else:
            shown = run_pygame(a, slot)
    finally:
        try:
            dev.set(mode="stop")
        except Exception as e:  # the screen must still be released if the device is gone
            print("stop failed:", e, file=sys.stderr)
        stop.set()
        th.join(1)
        print(f"shown {shown[0]} frames")


def run_fb(a, slot):
    """Framebuffer loop (e.g. a Raspberry Pi's HDMI screen without a desktop). Stops on SIGTERM/SIGINT."""
    from xcam.fbout import Framebuffer, letterbox
    fb = Framebuffer(a.fb)
    quit_ = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: quit_.set())
    signal.signal(signal.SIGINT, lambda *_: quit_.set())
    shown, t_win, n_win, fps = [0], time.monotonic(), 0, 0.0
    try:
        while not quit_.is_set():
            f = slot.get(0.2)
            if f is None:
                continue
            img = cv2.imdecode(np.frombuffer(f.data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            canvas = letterbox(img, fb.width, fb.height)
            n_win += 1
            shown[0] += 1
            now = time.monotonic()
            if now - t_win >= 1.0:
                fps, n_win, t_win = n_win / (now - t_win), 0, now
                print(f"fps {fps:.1f} id {f.frame_id}", flush=True)
            h, w = img.shape[:2]
            cv2.putText(canvas, f"{w}x{h} {fps:4.1f}fps", (8, fb.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            fb.show(canvas)
    finally:
        fb.show(np.zeros((fb.height, fb.width, 3), np.uint8))
        fb.close()
    return shown


def run_pygame(a, slot):
    import pygame  # imported late so --help and --fb work without a display
    pygame.init()
    info = pygame.display.Info()
    screen = None
    font = pygame.font.SysFont("monospace", 36, bold=True)
    big = pygame.font.SysFont("monospace", 72, bold=True)
    t_win, n_win, fps, last_id, shown = time.monotonic(), 0, 0.0, None, 0
    try:
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE)):
                    running = False
            f = slot.get(0.2)
            if f is None:
                continue
            img = cv2.imdecode(np.frombuffer(f.data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if screen is None:
                s = a.scale or max(1.0, int(info.current_h * 0.8 / h))
                size = (int(w * s), int(h * s) + 90)
                flags = pygame.FULLSCREEN if a.fullscreen else 0
                screen = pygame.display.set_mode(size, flags)
                pygame.display.set_caption(f"xcam {a.dev} {a.preset}")
            sw, sh = screen.get_width(), screen.get_height() - 90
            surf = pygame.image.frombuffer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes(), (w, h), "RGB")
            screen.blit(pygame.transform.scale(surf, (sw, sh)), (0, 0))
            n_win += 1
            shown += 1
            now = time.monotonic()
            if now - t_win >= 1.0:
                fps, n_win, t_win = n_win / (now - t_win), 0, now
                print(f"fps {fps:.1f} id {f.frame_id}", flush=True)
            pygame.draw.rect(screen, (0, 0, 0), (0, sh, sw, 90))
            lost = 0 if last_id is None else max(0, f.frame_id - last_id - 1)
            last_id = f.frame_id
            screen.blit(font.render(f"{w}x{h} {len(f.data) // 1024}KB  {fps:4.1f} fps  id {f.frame_id}"
                                    f"  skip {lost}", True, (255, 255, 255)), (16, sh + 24))
            # host wall clock, for photographing the stopwatch and this screen together (glass-to-glass)
            t = time.time()
            clock = time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"
            txt = big.render(clock, True, (255, 255, 0))
            screen.blit(txt, (sw - txt.get_width() - 16, sh + 8))
            pygame.display.flip()
    finally:
        pygame.quit()
    return [shown]


if __name__ == "__main__":
    main()
