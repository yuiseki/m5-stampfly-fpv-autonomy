#!/usr/bin/env python3
"""Hand the XIAO's frames to a live consumer without recording anything (record.py --passive --forward also records).

    .venv/bin/python host/tools/relay.py 127.0.0.1:5611

For a XIAO that streams to this computer by itself from boot. It may be switched on and off at any time. Only one process
can receive the stream, so this and record.py exclude each other. Ctrl-C ends it.
"""
import argparse
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xcam.forward import CaptureClock, Forwarder  # noqa: E402
from xcam.health import RxReporter  # noqa: E402
from xcam.proto import CTRL_PORT, HELLO_PORT, STREAM_PORT  # noqa: E402
from xcam.receivers import UdpXcReceiver  # noqa: E402


class Relay:
    def __init__(self, forward, tell):
        self.forward, self.ip, self.last_id, self.n = forward, None, None, 0
        self.capture = CaptureClock()
        self.reporter = RxReporter(lambda b: self.ip and tell(b, self.ip))

    def on_frame(self, f):
        self.forward(self.capture.usual_arrival(f.t_vsync_us, time.time()), f.frame_id, f.data)
        self.last_id, self.n = f.frame_id, self.n + 1

    def on_hello(self, data):
        try:
            self.ip = json.loads(data)["ip"]
        except (ValueError, KeyError, TypeError):
            pass

    def tick(self, now):
        self.reporter.tick(now, self.last_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("to", help="host:port of the consumer (xcam.forward)")
    ap.add_argument("--bind", default="0.0.0.0", help="receive only on this address")
    ap.add_argument("--dev", help="the XIAO's address (default: from its hello)")
    a = ap.parse_args()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def tell(b, ip):
        try:
            out.sendto(b, (ip, CTRL_PORT))
        except OSError:                            # switched off, or the access point is down
            pass

    relay = Relay(Forwarder(a.to).send, tell)
    relay.ip = a.dev
    rx = UdpXcReceiver(a.bind, STREAM_PORT)
    th = threading.Thread(target=rx.run, args=(stop, relay.on_frame, lambda e: None), daemon=True)
    th.start()
    hello = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    hello.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    hello.bind(("", HELLO_PORT))
    hello.settimeout(0.5)
    streaming, seen, t_seen = False, 0, time.monotonic()
    while not stop.is_set() and th.is_alive():
        try:
            relay.on_hello(hello.recv(8192))
        except TimeoutError:
            pass
        now = time.monotonic()
        relay.tick(now)
        if relay.n != seen:
            seen, t_seen = relay.n, now
        if (now - t_seen < 3.0 and seen > 0) != streaming:
            streaming = not streaming
            print("frames arrive" if streaming else "no frames", relay.ip or "", flush=True)
    failed = not stop.is_set()                     # the receiving thread died: let the service start it again
    stop.set()
    th.join(1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
