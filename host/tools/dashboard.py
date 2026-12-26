#!/usr/bin/env python3
"""The XIAO's video and the vehicle's telemetry on a small screen, drawn straight to the Linux framebuffer: no desktop,
no browser. Made for a Raspberry Pi with a 720x480 display and the ESP-NOW bridge on its USB.

    host/tools/relay.py 127.0.0.1:5611       (or scripts/field_pi.sh watch; record.py --passive --forward also records)
    .venv/bin/python host/tools/dashboard.py                          Ctrl-C ends it
    .venv/bin/python host/tools/dashboard.py --replay flights/<t>-hover.csv --png shot.png       without any hardware

Watch only: the vehicle gets nothing but the link's heartbeat. The dashboard owns the bridge's serial port, so stop it
before running a flight tool on this computer. The bridge may be plugged in later or pulled out: it is looked for again
every second (by BRIDGE_MAC of local.env, else the first Espressif device).

Five minutes without telemetry and without video (--saver) bring a bouncing logo; a touch, telemetry or video ends it.
The logo is any PNG with an alpha channel (--logo, default ~/images/dvd-logo.png); without the file it is a word.
"""
import argparse
import csv
import glob
import math
import mmap
import os
import select
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "host"))
from sfa.link import Link  # noqa: E402
from xcam import forward  # noqa: E402

W, H = 720, 480
VW, VH = 480, 360                                  # the video's part, top left
SPAN = 30.0                                        # [s] of the charts
BG, PANEL, GRID = (18, 16, 14), (34, 30, 26), (70, 62, 54)          # colours are BGR
TEXT, DIM = (235, 235, 230), (150, 145, 138)
GOOD, WARN, BAD = (120, 210, 90), (60, 190, 250), (70, 70, 245)
CYAN, ORANGE = (230, 200, 70), (60, 150, 250)
LOW_V, WEAK_V = 3.4, 3.75                          # [V] land now; too weak to fly on (docs/sim/gate-state.md)
NO_BATTERY_V = 2.5                                  # the reading on USB power alone is 1.68 V
LOGO_W, LOGO_H = 140, 84                           # the bouncing logo, its colours and speed [px/s] are those of
LOGO_COLORS = ((80, 80, 255), (255, 200, 80), (120, 255, 120), (80, 220, 255), (255, 120, 220), (80, 150, 255))
LOGO_SPEED = (62.5, 50.0)                          # yuiseki/pi-maplibre-native-slint-touch
STALE = 1.0                                        # [s] without news: show it as gone


class Model:
    """What is known right now. The receiving threads write, the drawing loop reads."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.lock = clock, threading.Lock()
        self.telem = self.image = None
        self.t_telem = self.t_image = -1e9
        self.telem_times, self.image_times = deque(maxlen=200), deque(maxlen=200)
        self.history = deque()                     # (t, height [m], yaw effort)
        self.bridge = "no bridge"

    def on_telem(self, m):
        now, (fr, rr, rl, fl) = self.clock(), m.motor
        with self.lock:
            self.telem, self.t_telem = m, now
            self.telem_times.append(now)
            self.history.append((now, m.tof_bottom_mm / 1000.0, fr + rl - rr - fl))
            while self.history[0][0] < now - SPAN:
                self.history.popleft()

    def on_jpeg(self, data):
        with self.lock:
            self.image, self.t_image = data, self.clock()
            self.image_times.append(self.t_image)

    def snapshot(self):
        with self.lock:
            now = self.clock()
            rate = lambda q: sum(t > now - 2.0 for t in q) / 2.0                 # noqa: E731
            return SimpleNamespace(now=now, telem=self.telem if now - self.t_telem < STALE else None,
                                   jpeg=self.image if now - self.t_image < STALE else None, t_image=self.t_image, t_telem=self.t_telem,
                                   telem_rate=rate(self.telem_times), fps=rate(self.image_times),
                                   history=list(self.history), bridge=self.bridge)


# ------------------------------------------------------------------ drawing
def text(im, s, x, y, size=0.5, color=TEXT, thick=1, right=False):
    if right:
        x -= cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, thick)[0][0]
    cv2.putText(im, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def battery_color(v):
    return BAD if v < LOW_V else WARN if v < WEAK_V else GOOD


def draw_video(im, s, frame):
    if frame is None:
        im[:VH, :VW] = (26, 23, 20)
        text(im, "NO VIDEO", VW / 2 - 78, VH / 2, 1.0, DIM, 2)
        return
    im[:VH, :VW] = cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA)
    t = s.telem
    if t is not None:                              # the horizon by the vehicle's attitude (roll right, pitch nose up)
        f, (roll, pitch) = 0.75 * 367.6, t.att[:2]
        c = np.array([VW / 2, VH / 2 + f * math.tan(max(-1.0, min(1.0, pitch)))])
        d = np.array([math.cos(roll), -math.sin(roll)])
        for a, b in ((-150, -40), (40, 150)):
            p, q = c + a * d, c + b * d
            ok, p, q = cv2.clipLine((0, 0, VW, VH), tuple(int(v) for v in p), tuple(int(v) for v in q))
            if ok:
                cv2.line(im, p, q, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.line(im, p, q, GOOD, 2, cv2.LINE_AA)
        cv2.drawMarker(im, (VW // 2, VH // 2), TEXT, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)


def draw_side(im, s):
    x0, x1, t = VW + 12, W - 12, s.telem
    if t is None:
        text(im, "NO TELEMETRY", x0, 34, 0.7, DIM, 2)
        text(im, s.bridge, x0, 58, 0.45, DIM)
    else:
        name = t.state_name.replace("_", " ")
        text(im, name, x0, 34, 0.7 if len(name) < 13 else 0.55, WARN if t.armed else GOOD, 2)
        text(im, t.mode_name.replace("_", " "), x0, 58, 0.45, DIM)
        v = t.battery_mv / 1000.0
        text(im, "BATTERY", x0, 92, 0.42, DIM)
        on_usb = v < NO_BATTERY_V
        text(im, "USB" if on_usb else f"{v:.2f} V", x1, 96, 0.75, DIM if on_usb else battery_color(v), 2, right=True)
        cv2.rectangle(im, (x0, 104), (x1, 114), GRID, 1)
        if not on_usb:
            cv2.rectangle(im, (x0 + 1, 105), (x0 + 1 + int((x1 - x0 - 2) * max(0.0, min(1.0, (v - 3.3) / 0.95))), 113), battery_color(v), -1)
        text(im, "HEIGHT", x0, 146, 0.42, DIM)
        text(im, f"{t.tof_bottom_mm / 1000.0:.2f} m", x1, 150, 0.75, CYAN, 2, right=True)
        text(im, "SPEED", x0, 180, 0.42, DIM)
        text(im, f"{math.hypot(*t.vel[:2]):.2f} m/s", x1, 184, 0.6, TEXT, 1, right=True)
        text(im, "ROLL PITCH YAW [deg]", x0, 214, 0.42, DIM)
        text(im, "{:+4d} {:+4d} {:+4d}".format(*(round(math.degrees(a)) for a in t.att)), x1, 236, 0.6, TEXT, 1, right=True)
    cv2.line(im, (x0, 254), (x1, 254), GRID, 1)
    for y, label, value, ok in ((278, "TELEMETRY", f"{s.telem_rate:.0f}/s", s.telem_rate >= 42), (302, "VIDEO", f"{s.fps:.0f} fps", s.fps >= 30),
                                (326, "SIGNAL", "-" if t is None else f"{t.rssi} dBm", t is not None and t.rssi > -70)):
        text(im, label, x0, y, 0.42, DIM)
        text(im, value, x1, y, 0.55, GOOD if ok else BAD, 1, right=True)
    text(im, time.strftime("%H:%M:%S"), x1, 350, 0.45, DIM, right=True)


def draw_motors(im, s):
    """Four bars where the motors sit, seen from above, nose up."""
    text(im, "MOTORS %", 10, VH + 16, 0.4, DIM)
    m = s.telem.motor if s.telem else (0, 0, 0, 0)
    for duty, name, x, y in zip(m, ("FR", "RR", "RL", "FL"), (124, 124, 12, 12), (24, 72, 72, 24)):
        y += VH
        part = max(0.0, min(1.0, duty / 1000.0))
        cv2.rectangle(im, (x, y + 16), (x + 100, y + 30), GRID, 1)
        cv2.rectangle(im, (x + 1, y + 17), (x + 1 + int(98 * part), y + 29), BAD if part > 0.985 else WARN if part > 0.92 else GOOD, -1)
        text(im, name, x, y + 11, 0.4, DIM)
        text(im, f"{100 * part:.0f}", x + 100, y + 11, 0.45, TEXT, right=True)


def draw_chart(im, s, x, w, label, column, lo, hi, color, unit):
    y, h = VH + 22, H - VH - 30
    cv2.rectangle(im, (x, y), (x + w, y + h), PANEL, -1)
    zero = y + h - int(h * (0.0 - lo) / (hi - lo))
    cv2.line(im, (x, zero), (x + w, zero), GRID, 1)
    text(im, label, x, VH + 16, 0.4, DIM)
    text(im, unit, x + w, VH + 16, 0.4, DIM, right=True)
    if len(s.history) > 1:
        a = np.array(s.history)
        px = x + w * (1.0 + (a[:, 0] - s.now) / SPAN)
        py = y + h * (1.0 - (np.clip(a[:, column], lo, hi) - lo) / (hi - lo))
        gaps = np.flatnonzero(np.diff(a[:, 0]) > STALE) + 1                # no line across a loss of the link
        for part in np.split(np.c_[px, py], gaps):
            cv2.polylines(im, [np.clip(part, (x, y), (x + w, y + h)).astype(np.int32)], False, color, 1, cv2.LINE_AA)


def draw(s, frame):
    """The whole screen (H, W, 3) BGR from a Model.snapshot() and the decoded video frame or None."""
    im = np.full((H, W, 3), BG, np.uint8)
    draw_video(im, s, frame)
    draw_side(im, s)
    draw_motors(im, s)
    draw_chart(im, s, 244, 226, "HEIGHT 30 s", 1, 0.0, 1.5, CYAN, "0..1.5 m")
    draw_chart(im, s, 484, 226, "YAW EFFORT 30 s", 2, -1000, 1000, ORANGE, "+-1000")
    return im


# ------------------------------------------------------------------ screensaver
def load_logo(path):
    """The logo's shape (LOGO_H, LOGO_W) from the PNG's alpha channel, or a word if there is no such picture."""
    im = cv2.imread(os.path.expanduser(path), cv2.IMREAD_UNCHANGED)
    if im is not None and im.ndim == 3 and im.shape[2] == 4:
        return cv2.resize(im[:, :, 3], (LOGO_W, LOGO_H), interpolation=cv2.INTER_AREA)
    mask = np.zeros((LOGO_H, LOGO_W), np.uint8)
    cv2.putText(mask, "StampFly", (6, LOGO_H // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2, cv2.LINE_AA)
    return mask


class Saver:
    """A bouncing logo after `after` seconds without telemetry, video or touch (0: never)."""

    def __init__(self, after, now, logo="~/images/dvd-logo.png"):
        self.after, self.t_touch, self.mask = after, now, load_logo(logo)
        self.x, self.y, (self.vx, self.vy) = 40.0, 40.0, LOGO_SPEED
        self.color, self.t = 0, None

    def touch(self, now):
        self.t_touch = now

    def active(self, now, s):
        return self.after > 0 and now - max(self.t_touch, s.t_telem, s.t_image) >= self.after

    def draw(self, now):
        dt = 0.0 if self.t is None else min(now - self.t, 0.1)
        self.t = now
        v = self.vx, self.vy
        self.x, self.y = self.x + self.vx * dt, self.y + self.vy * dt
        if not 0 <= self.x <= W - LOGO_W:
            self.x, self.vx = (0.0, abs(self.vx)) if self.x < 0 else (float(W - LOGO_W), -abs(self.vx))
        if not 0 <= self.y <= H - LOGO_H:
            self.y, self.vy = (0.0, abs(self.vy)) if self.y < 0 else (float(H - LOGO_H), -abs(self.vy))
        if (self.vx, self.vy) != v:
            self.color = (self.color + 1) % len(LOGO_COLORS)
        im, x, y = np.zeros((H, W, 3), np.uint8), int(self.x), int(self.y)
        im[y:y + LOGO_H, x:x + LOGO_W] = self.mask[..., None] / 255.0 * LOGO_COLORS[self.color]
        return im


# ------------------------------------------------------------------ screen
class Framebuffer:
    """/dev/fb0, with the text console cleared and its cursor hidden, which would blink through the picture."""

    def __init__(self, path="/dev/fb0", tty="/dev/tty1"):
        info = Path("/sys/class/graphics") / Path(path).name
        self.w, self.h = (int(v) for v in (info / "virtual_size").read_text().split(","))
        self.bits, self.stride = int((info / "bits_per_pixel").read_text()), int((info / "stride").read_text())
        if self.bits not in (16, 32):
            raise SystemExit(f"{path}: {self.bits} bits per pixel are not supported")
        self.f = open(path, "r+b", buffering=0)
        self.map = mmap.mmap(self.f.fileno(), self.stride * self.h)
        self.mem = np.frombuffer(self.map, np.uint8).reshape(self.h, self.stride)
        self.tty = None
        try:
            self.tty = os.open(tty, os.O_WRONLY | os.O_NOCTTY)
            os.write(self.tty, b"\033[?25l\033[2J\033[H")
        except OSError as e:
            print(f"{tty}: {e}; the console may write over the picture", file=sys.stderr)

    def show(self, im):
        if im.shape[:2] != (self.h, self.w):
            im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA)
        px = cv2.cvtColor(im, cv2.COLOR_BGR2BGR565 if self.bits == 16 else cv2.COLOR_BGR2BGRA)
        n = self.w * self.bits // 8
        self.mem[:, :n] = px.reshape(self.h, n)

    def close(self):
        self.mem[:] = 0
        if self.tty is not None:
            os.write(self.tty, b"\033[?25h")
            os.close(self.tty)


# ------------------------------------------------------------------ inputs
def bridge_port():
    """The bridge's by-id path: BRIDGE_MAC of local.env if there is one, else the first Espressif device. Or None."""
    env = ROOT / "local.env"
    mac = next((x.split("=", 1)[1].strip().strip('"').upper() for x in env.read_text().splitlines()
                if x.startswith("BRIDGE_MAC=")), "") if env.exists() else ""
    return next(iter(sorted(glob.glob(f"/dev/serial/by-id/usb-Espressif*{mac}*"))), None)


def read_bridge(model, port, stop):
    while not stop.is_set():
        dev = port or bridge_port()
        if not dev or not os.path.exists(dev):
            model.bridge = "bridge not plugged in"
            stop.wait(1.0)
            continue
        try:
            with Link.open(dev, on_telem=model.on_telem) as link:
                model.bridge = "waiting for the vehicle"
                while not stop.wait(0.5) and os.path.exists(dev) and all(t.is_alive() for t in link._threads):
                    pass
        except Exception as e:                     # pulled out while opening or closing: look again
            model.bridge = str(e)[:30]
            stop.wait(1.0)


def touch_devices(root="/sys/class/input"):
    """The input devices that report BTN_TOUCH: not the keyboards and buttons, which HDMI and audio devices pretend to be."""
    found = []
    for f in sorted(Path(root).glob("event*/device/capabilities/key")):
        words = f.read_text().split()[::-1]        # of 64 bits, the highest first
        if len(words) > 0x14A // 64 and int(words[0x14A // 64], 16) >> 0x14A % 64 & 1:
            found.append(f"/dev/input/{f.parents[2].name}")
    return found


def read_touch(saver, stop, clock=time.monotonic):
    while not stop.is_set():
        fds = []
        try:
            for dev in touch_devices():
                fds.append(os.open(dev, os.O_RDONLY | os.O_NONBLOCK))
            while fds and not stop.is_set():
                for fd in select.select(fds, [], [], 0.3)[0]:
                    if os.read(fd, 4096):
                        saver.touch(clock())
        except OSError as e:                       # no permission (group input), or unplugged: look again
            print(f"touch: {e}", file=sys.stderr)
        finally:
            for fd in fds:
                os.close(fd)
        stop.wait(5.0)


def read_frames(model, bind, stop):
    host, port = bind.rsplit(":", 1)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, int(port)))
        sock.settimeout(0.3)
        while not stop.is_set():
            try:
                model.on_jpeg(forward.unpack(sock.recv(65535))[2])
            except (TimeoutError, struct.error):
                pass


def replay(model, path, stop, speed=1.0):
    """A flight log as if it came in now."""
    while not stop.is_set():
        t0, first = time.monotonic(), None
        for r in csv.DictReader(open(path)):
            if not r.get("m1"):
                continue
            num = lambda k: float(r.get(k) or 0.0)                              # noqa: E731
            first = num("wall") if first is None else first
            if stop.wait(max(0.0, (num("wall") - first) / speed - (time.monotonic() - t0))):
                return
            deg = max(abs(num("roll")), abs(num("pitch"))) > 1.6 or "hover" in str(path)       # fly_hover.py logs degrees
            model.on_telem(SimpleNamespace(state_name=r["state"], mode_name=r["mode"], armed=r["state"] != "IDLE_GROUND", rssi=int(num("rssi")),
                                           battery_mv=int(num("battery_mv")), tof_bottom_mm=int(num("tof_mm")), motor=tuple(int(num(f"m{i}")) for i in (1, 2, 3, 4)),
                                           vel=[num("vx"), num("vy"), num("vz")], att=[num(k) * (math.pi / 180 if deg else 1) for k in ("roll", "pitch", "yaw")]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="the bridge's serial port (default: found by itself)")
    ap.add_argument("--frames", default="127.0.0.1:5611", help="where relay.py or record.py --forward sends the frames")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--fb", default="/dev/fb0")
    ap.add_argument("--png", help="write one picture here after --seconds instead of using the screen")
    ap.add_argument("--seconds", type=float, default=0.0, help="end after this long (0: run on)")
    ap.add_argument("--replay", help="show this flight log instead of the bridge")
    ap.add_argument("--saver", type=float, default=300.0, help="[s] without telemetry and video until the screensaver (0: never)")
    ap.add_argument("--logo", default="~/images/dvd-logo.png", help="a PNG with an alpha channel for the screensaver")
    a = ap.parse_args()
    stop, model = threading.Event(), Model()
    saver = Saver(a.saver, time.monotonic(), a.logo)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    threads = [threading.Thread(target=read_frames, args=(model, a.frames, stop), daemon=True),
               threading.Thread(target=replay, args=(model, a.replay, stop), daemon=True) if a.replay else
               threading.Thread(target=read_bridge, args=(model, a.port, stop), daemon=True)]
    if not a.png:
        threads.append(threading.Thread(target=read_touch, args=(saver, stop), daemon=True))
    for t in threads:
        t.start()
    screen = None if a.png else Framebuffer(a.fb)
    frame, shown, t0, drawn, busy, im = None, None, time.monotonic(), 0, 0.0, None
    saving = False
    try:
        while not stop.is_set() and (not a.seconds or time.monotonic() - t0 < a.seconds):
            t = time.monotonic()
            s = model.snapshot()
            if s.jpeg is None:
                frame = None
            elif s.t_image != shown:
                new = cv2.imdecode(np.frombuffer(s.jpeg, np.uint8), cv2.IMREAD_COLOR)
                frame, shown = new if new is not None else frame, s.t_image
            if saver.active(s.now, s) != saving:
                saving = not saving
                print("screensaver", "on" if saving else "off", flush=True)
            im = saver.draw(s.now) if saving else draw(s, frame)
            if screen:
                screen.show(im)
            drawn, busy = drawn + 1, busy + time.monotonic() - t
            stop.wait(max(0.0, 1.0 / a.fps - (time.monotonic() - t)))
    finally:
        stop.set()
        for t in threads:
            t.join(2.0)
        if screen:
            screen.close()
    if a.png and im is not None:
        cv2.imwrite(a.png, im)
    print(f"{drawn / (time.monotonic() - t0):.1f} pictures/s, {1e3 * busy / max(drawn, 1):.1f} ms each")


if __name__ == "__main__":
    main()
