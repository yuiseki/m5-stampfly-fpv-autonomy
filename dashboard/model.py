"""What is known right now, between the threads that receive and the loop that draws."""
import threading
import time
from collections import deque
from types import SimpleNamespace

from .layout import SPAN, STALE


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
