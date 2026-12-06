#!/usr/bin/env python3
"""Serve the vehicle's telemetry to the browser visualiser (viz/) over WebSocket.

    .venv/bin/python host/tools/viz_bridge.py --port <bridge by-id>      # ws://127.0.0.1:8807
    (cd viz && npm run dev)                                               # http://127.0.0.1:5173/

Watch only: this sends nothing but the link heartbeat. It owns the serial port, so stop it before running
fly_hover.py; to watch a flight, run fly_hover.py --viz instead (same WebSocket, same viewer).
"""
import argparse
import os
import signal
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.link import Link  # noqa: E402
from sfa.vizserver import Feed, VizServer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="bridge serial device (by-id path)")
    ap.add_argument("--ws-host", default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=8807)
    a = ap.parse_args()

    srv = VizServer(a.ws_host, a.ws_port).start()
    feed = Feed(srv)
    quit_ = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: quit_.set())
    signal.signal(signal.SIGTERM, lambda *_: quit_.set())
    print(f"WebSocket ws://{a.ws_host}:{srv.port}  (viewer: cd viz && npm run dev)", flush=True)
    with Link.open(a.port, on_telem=feed.on_telem):
        while not quit_.wait(1.0):
            feed.refresh()
    srv.stop()


if __name__ == "__main__":
    main()
