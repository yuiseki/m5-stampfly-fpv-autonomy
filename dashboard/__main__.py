"""The XIAO's video and the vehicle's telemetry on a small screen, drawn straight to the Linux framebuffer: no desktop,
no browser. Made for a Raspberry Pi with a 720x480 display and the ESP-NOW bridge on its USB.

    scripts/field_pi.sh watch && scripts/field_pi.sh dashboard        the usual way
    .venv/bin/python -m dashboard                                     by hand, from the top of the repository. Ctrl-C ends it
    .venv/bin/python -m dashboard --demo --png shot.png --seconds 5   without any hardware

Watch only: the vehicle gets nothing but the link's heartbeat. The dashboard owns the bridge's serial port. Beside a flight
tool on this computer run it with --telem: the tool has the port and passes the telemetry on (fly_policy.py --telem-to). The bridge may be plugged in later or pulled out: it is looked for again
every second (by BRIDGE_MAC of local.env, else the first Espressif device). See README.md.
"""
import argparse
import signal
import threading
import time

import cv2
import numpy as np

from .draw import draw
from .inputs import ROOT, demo, play, read_bridge, read_frames, read_passed_on, read_touch, replay
from .model import Model
from .screen import Framebuffer
from .screensaver import Saver

DEMO_VIEW = ROOT / "docs" / "images" / "sim" / "gate-corners.gif"


def main():
    ap = argparse.ArgumentParser(prog="python -m dashboard", description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="the bridge's serial port (default: found by itself)")
    ap.add_argument("--telem", nargs="?", const="127.0.0.1:5612", metavar="HOST:PORT",
                    help="leave the bridge alone and show the telemetry a flight tool passes on (fly_policy.py --telem-to)")
    ap.add_argument("--frames", default="127.0.0.1:5611", help="where relay.py or record.py --forward sends the frames")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--fb", default="/dev/fb0")
    ap.add_argument("--png", help="write one picture here after --seconds instead of using the screen")
    ap.add_argument("--seconds", type=float, default=0.0, help="end after this long (0: run on)")
    ap.add_argument("--replay", help="show this flight log instead of the bridge")
    ap.add_argument("--view", help="show this video file instead of the camera")
    ap.add_argument("--demo", action="store_true", help="no hardware: an invented flight, and the simulator's video")
    ap.add_argument("--saver", type=float, default=300.0, help="[s] without telemetry and video until the screensaver (0: never)")
    ap.add_argument("--logo", default="~/images/dvd-logo.png", help="a PNG with an alpha channel for the screensaver")
    a = ap.parse_args()
    stop, model = threading.Event(), Model()
    saver = Saver(a.saver, time.monotonic(), a.logo)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    view = a.view or (DEMO_VIEW if a.demo else None)
    video = (play, (model, view, stop)) if view else (read_frames, (model, a.frames, stop))
    vehicle = (replay, (model, a.replay, stop)) if a.replay else (demo, (model, stop)) if a.demo else (read_passed_on, (model, a.telem, stop)) if a.telem else (read_bridge, (model, a.port, stop))
    threads = [threading.Thread(target=f, args=args, daemon=True) for f, args in (video, vehicle)]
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
