"""Telemetry to the browser visualiser (viz/) over WebSocket (tested in host/tests/test_vizserver.py).

The serial port to the bridge can be opened by one process only, so this is not a separate bridge process:
whoever owns the Link (host/tools/viz_bridge.py, or fly_hover.py --viz) feeds its telemetry into a VizServer.
The server runs its own asyncio loop in a daemon thread; publish() is thread-safe and never blocks the caller.
"""
import asyncio
import collections
import json
import math
import threading
import time

import websockets


def _num(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def telem_message(f, hz, link):
    """One telemetry frame as the JSON message the viewer reads. Angles in rad (roll, pitch, yaw: ZYX, NED/FRD)."""
    return {
        "type": "telemetry",
        "link": bool(link),
        "hz": int(hz),
        "roll": _num(f.att[0]), "pitch": _num(f.att[1]), "yaw": _num(f.att[2]),
        "voltageMv": f.battery_mv, "batteryPct": f.battery_pct,
        "state": f.state_name, "mode": f.mode_name, "guidMode": f.guid_mode, "armed": bool(f.armed),
        "tofM": f.tof_bottom_mm / 1000 if f.tof_bottom_mm else None,
        "pos": [_num(v) for v in f.pos], "vel": [_num(v) for v in f.vel],
        "motor": list(f.motor), "flags": f.flags, "rssi": f.rssi, "cmdAgeMs": f.cmd_age_ms,
    }


class RateMeter:
    """Frames per second over the last window_s (host monotonic time)."""

    def __init__(self, window_s=1.0):
        self.window_s = window_s
        self.times = collections.deque()

    def tick(self, now):
        self.times.append(now)
        self._trim(now)

    def hz(self, now):
        self._trim(now)
        return round(len(self.times) / self.window_s)

    def _trim(self, now):
        while self.times and now - self.times[0] > self.window_s:
            self.times.popleft()


class Feed:
    """Telemetry frames into a server: every frame with the current rate; refresh() marks the link lost after 1 s."""

    def __init__(self, srv, lost_s=1.0):
        self.srv, self.lost_s = srv, lost_s
        self.rate = RateMeter()
        self.last, self.last_t = None, 0.0

    def on_telem(self, f, now=None):
        now = time.monotonic() if now is None else now
        self.rate.tick(now)
        self.last, self.last_t = f, now
        self.srv.publish(telem_message(f, self.rate.hz(now), True))

    def refresh(self, now=None):
        """Call about once a second."""
        now = time.monotonic() if now is None else now
        if self.last is not None and now - self.last_t > self.lost_s:
            self.srv.publish(telem_message(self.last, self.rate.hz(now), False))


class VizServer:
    def __init__(self, host="127.0.0.1", port=8807):
        self.host, self.port = host, port
        self._latest = None
        self._clients = set()
        self._loop = None
        self._ready = threading.Event()
        self._thread = None
        self._error = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="vizserver", daemon=True)
        self._thread.start()
        self._ready.wait(5)
        if self._error:
            raise self._error
        return self

    def _run(self):
        asyncio.run(self._main())

    async def _main(self):
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        try:
            server = await websockets.serve(self._handler, self.host, self.port)
        except OSError as e:
            self._error = e
            self._ready.set()
            return
        self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        async with server:
            await self._stop.wait()

    async def _handler(self, ws):
        self._clients.add(ws)
        try:
            if self._latest is not None:
                await ws.send(self._latest)
            await ws.wait_closed()
        finally:
            self._clients.discard(ws)

    def _send_all(self, text):
        for ws in list(self._clients):
            # a client that cannot keep up is dropped rather than buffered without bound
            if ws.transport is not None and ws.transport.get_write_buffer_size() > 1 << 20:
                asyncio.ensure_future(ws.close())
                continue
            asyncio.ensure_future(self._safe_send(ws, text))

    async def _safe_send(self, ws, text):
        try:
            await ws.send(text)
        except websockets.ConnectionClosed:
            pass

    def publish(self, msg):
        text = json.dumps(msg)
        if msg.get("type") == "telemetry":
            self._latest = text
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._send_all, text)

    def stop(self):
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(2)
