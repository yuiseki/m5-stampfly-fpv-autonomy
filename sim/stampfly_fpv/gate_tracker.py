"""The corner network and the gate filter fed live: forwarded camera frames and telemetry in, the vehicle's position
relative to the gate out. A thread of its own looks at the newest frame whenever it is done with the last one, so a
slow computer sees fewer frames, not older ones; between them the filter runs on the telemetry.
"""
import pickle
import threading
import time
from collections import deque

import jax
import numpy as np

from . import gate_corners as GC
from .pair_filter import make_filter

IMAGE = (320, 240)           # (width, height) the network was trained on


def corner_finder(checkpoint, cam):
    """image (240, 320, 3) RGB in [0, 1] -> pixels (8, 2), confidence (8,)."""
    ck = pickle.load(open(checkpoint, "rb"))
    net = GC.CornerNet(width=ck["width"])
    f = jax.jit(lambda x: GC.decode(jax.nn.sigmoid(net.apply(ck["params"], x)), cam))
    f(np.zeros((IMAGE[1], IMAGE[0], 3), np.float32))            # compile now
    return lambda x: tuple(np.asarray(v) for v in f(x))


class GateTracker:
    def __init__(self, cfg, find, frames, conf=0.4, clock=time.time):
        """find: corner_finder(); frames: runner.ForwardedFrames at IMAGE size (or anything with its take())."""
        self.filter, self.find, self.frames, self.conf, self.clock = make_filter(cfg), find, frames, conf, clock
        self._cfg = cfg
        self.n = 0                                   # frames looked at
        self.failed = 0                              # ... and those that the arithmetic failed on
        self.took = deque(maxlen=200)                # [s] from taking a frame to the corrected position
        self.corners = None                          # (pixels, confidence) of the last frame
        self.room = self.hover = None                # with positions from a map of the room: their receiver, and the hover throttle
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = None

    def telemetry(self, telem, t=None):
        """A telemetry frame of the vehicle (sfa.proto), received at t (default: now). Before take-off the vehicle's own
        position and velocity stay at zero, also when it is carried: the height is then the ToF sensor's."""
        flying = telem.state_name not in ("IDLE_GROUND", "IDLE_HELD")
        # flying, and exactly nothing: the firmware pins its estimate to the floor for a reading of a few centimetres
        pinned = flying and not any(telem.vel) and not any(telem.pos)
        height = -telem.pos[2] if flying else telem.tof_bottom_mm / 1000.0
        if pinned:
            return
        with self._lock:
            self.filter.use_velocity = flying
            # true when the vehicle sent it, not when it came (sfa.link.Link: late)
            if t is None:
                t = self.clock() - getattr(telem, "late", 0.0)
                t = max(t, self.filter.tel[-1][0] + 1e-4) if self.filter.tel else t
            self.filter.telemetry(t, telem.att, telem.vel, height,
                                  tof=telem.tof_bottom_mm / 1000.0)

    def forget(self):
        """Right before the take-off: what it saw while it waited does not count. The gate came into view for some seconds, then 40 s of
        reckoning without it put the vehicle 4.5 m behind the gate, and it landed at once (2027-01-01)."""
        with self._lock:
            self.filter = make_filter(self._cfg)

    def position(self, t, p):
        """The camera was at p (gate frame) at t: from a map of the room."""
        with self._lock:
            return self.filter.position(t, p)

    def next_gate(self):
        """Of a pair: it is through this one."""
        with self._lock:
            self.filter.next_gate()

    def look(self):
        """Take the newest frame, if there is a new one. True if there was."""
        f = self.frames.take()
        if f is None:
            return False
        t0 = time.perf_counter()
        t_cap, _, img = f
        uv, conf = self.find(img)
        with self._lock:
            self.filter.frame(t_cap, uv, conf > self.conf)
        self.corners = uv, conf
        self.n += 1
        self.took.append(time.perf_counter() - t0)
        return True

    def state(self, t=None):
        """gate_filter.State at t (default: now), or None before the filter has found the gate."""
        with self._lock:
            return self.filter.state(self.clock() if t is None else t) if self.filter.ready else None

    # ------------------------------------------------------------------ as a thread
    def start(self):
        def run():
            while not self._stop.is_set():
                try:
                    if not self.look():
                        self._stop.wait(0.001)
                except (ArithmeticError, np.linalg.LinAlgError) as e:        # without this thread it flies on blind: the next picture may do
                    self.failed += 1
                    print(f"a picture could not be used ({self.failed}): {e}", flush=True)
        self._th = threading.Thread(target=run, daemon=True, name="gate-tracker")
        self._th.start()
        return self

    def close(self):
        self._stop.set()
        if self._th:
            self._th.join(1)
