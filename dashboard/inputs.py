"""Where the news comes from: the bridge, the video, the touchscreen, or a recorded or invented flight."""
import csv
import glob
import math
import os
import select
import socket
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "host"))
from sfa.link import Link  # noqa: E402
from sfa import proto  # noqa: E402
from xcam import forward  # noqa: E402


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


def read_passed_on(model, bind, stop):
    """Telemetry a flight tool on this computer passes on (sfa/passon.py): the bridge's serial port is the tool's."""
    host, port = bind.rsplit(":", 1)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, int(port)))
        sock.settimeout(0.3)
        model.bridge = "waiting for the flight tool"
        while not stop.is_set():
            try:
                f = proto.parse(sock.recv(4096))
            except TimeoutError:
                continue
            if f is not None and f.type == "telem":
                model.bridge = "from the flight tool"
                model.on_telem(f)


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


def demo(model, stop, hz=50.0, clock=time.monotonic):
    """Telemetry of a vehicle that does not exist, to look at the screen without one."""
    t0 = clock()
    while not stop.wait(1.0 / hz):
        t = clock() - t0
        roll, pitch, turn = 0.16 * math.sin(1.1 * t), 0.12 * math.sin(0.7 * t + 1.0), 90.0 * math.sin(0.45 * t)
        lift = 780.0 + 40.0 * math.sin(1.7 * t)
        model.on_telem(SimpleNamespace(state_name="DEMO", mode_name="NO_VEHICLE", armed=True, rssi=-48, battery_mv=int(4100 - 10 * (t % 60)),
                                       tof_bottom_mm=int(800 + 180 * math.sin(0.6 * t)), motor=tuple(int(lift + k * turn) for k in (1, -1, 1, -1)),
                                       vel=[0.4 * math.cos(0.7 * t), 0.2 * math.sin(1.1 * t), 0.0], att=[roll, pitch, 0.5 * math.sin(0.3 * t)]))


def play(model, path, stop):
    """A video file, over and over, in place of the camera."""
    while not stop.is_set():
        film = cv2.VideoCapture(str(path))
        if not film.isOpened():
            raise SystemExit(f"cannot open {path}")
        wait = 1.0 / (film.get(cv2.CAP_PROP_FPS) or 25.0)
        while not stop.wait(wait):
            ok, frame = film.read()
            if not ok:
                break
            model.on_jpeg(cv2.imencode(".jpg", frame)[1].tobytes())
        film.release()
