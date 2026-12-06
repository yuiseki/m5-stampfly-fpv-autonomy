"""Control channel to the device, discovery, and clock synchronisation.

Clock model: host CLOCK_MONOTONIC (ns) vs device esp_timer (us). Each ping gives
t1 (host send), t2 (device recv), t3 (device send), t4 (host recv). The device
midpoint (t2+t3)/2 corresponds to the host midpoint (t1+t4)/2 within
+-(rtt - (t3-t2))/2. We keep the low-RTT samples and fit host = a*dev + b, so
drift (a != 1) is estimated, and report the residual and the RTT bound.
"""
import json
import socket
import threading
import time

import numpy as np

from .proto import CTRL_PORT, HELLO_PORT


def mono_ns():
    return time.monotonic_ns()


class Device:
    def __init__(self, ip, bind_ip="0.0.0.0", timeout=1.0):
        self.ip = ip
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind_ip, 0))
        self.sock.settimeout(timeout)
        self.lock = threading.Lock()

    def cmd(self, text, retries=3, timeout=None):
        """Send a text command; return the reply string. Raises on 'err' or timeout."""
        with self.lock:
            if timeout:
                self.sock.settimeout(timeout)
            last = None
            for _ in range(retries):
                self.sock.sendto(text.encode(), (self.ip, CTRL_PORT))
                try:
                    while True:
                        data, _ = self.sock.recvfrom(2048)
                        r = data.decode(errors="replace")
                        if not r.startswith("pong"):
                            break
                except socket.timeout as e:
                    last = e
                    continue
                if r.startswith("err"):
                    raise RuntimeError(f"device: {r} (cmd: {text})")
                return r
            raise TimeoutError(f"no reply to {text!r} from {self.ip}: {last}")

    def set(self, **kv):
        args = " ".join(f"{k}={v}" for k, v in kv.items())
        return self.cmd("set " + args, timeout=10)

    def info(self):
        r = self.cmd("info")
        return dict(tok.split("=", 1) for tok in r.split()[1:])

    def get(self):
        r = self.cmd("get")
        return dict(tok.split("=", 1) for tok in r.split()[1:])

    def ping(self):
        """One clock-sync exchange -> (t1_ns, t2_us, t3_us, t4_ns) or None."""
        with self.lock:
            t1 = mono_ns()
            self.sock.sendto(f"ping {t1}".encode(), (self.ip, CTRL_PORT))
            try:
                while True:
                    data, _ = self.sock.recvfrom(2048)
                    t4 = mono_ns()
                    p = data.decode().split()
                    if p[0] == "pong" and int(p[1]) == t1:
                        return t1, int(p[2]), int(p[3]), t4
            except (socket.timeout, ValueError, IndexError):
                return None


def discover(bind_ip="0.0.0.0", timeout=5.0):
    """Wait for a broadcast hello/stats packet; return its JSON dict."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", HELLO_PORT))
    s.settimeout(timeout)
    try:
        data, addr = s.recvfrom(4096)
        return json.loads(data)
    finally:
        s.close()


class ClockSync:
    """Background pinger + fitted device->host time mapping."""

    def __init__(self, dev, period_s=0.1, log=None):
        self.dev = dev
        self.period = period_s
        self.samples = []  # (t1, t2, t3, t4)
        self.log = log
        self._stop = threading.Event()
        self._th = None
        self.a = None
        self.b = None

    def collect(self, n, period_s=0.02, max_misses=None):
        """Up to n pings; stop early after max_misses unanswered pings in a row. Returns the samples taken."""
        got = misses = 0
        for _ in range(n):
            if self._take():
                got, misses = got + 1, 0
            else:
                misses += 1
                if max_misses is not None and misses >= max_misses:
                    break
            time.sleep(period_s)
        return got

    def _take(self):
        r = self.dev.ping()
        if r:
            self.samples.append(r)
            if self.log:
                self.log.write(json.dumps({"t1": r[0], "t2": r[1], "t3": r[2], "t4": r[3]}) + "\n")
        return bool(r)

    def start(self):
        def run():
            while not self._stop.wait(self.period):
                self._take()
        self._th = threading.Thread(target=run, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(2)

    def fit(self, **kw):
        r = fit_clock(self.samples, **kw)
        self.a, self.b = r["a"], r["b"]
        return r

    def dev_to_host_ns(self, dev_us):
        return self.a * dev_us + self.b


def fit_clock(samples, slack_us=300.0, rel=1.25, min_used=10):
    """Fit host_ns = a*dev_us + b on the near-minimum-RTT samples only.

    A sample's midpoint error is at most half its RTT, so only samples whose RTT is
    within rel*min+slack are used. Quiet pre/post-stream pings give the time span
    needed to estimate drift.
    """
    if len(samples) < 5:
        raise RuntimeError("not enough clock samples")
    S = np.array(samples, dtype=np.float64)
    t1, t2, t3, t4 = S.T
    rtt = (t4 - t1) - (t3 - t2) * 1e3  # ns
    hmid = (t1 + t4) / 2
    dmid = (t2 + t3) / 2
    thr = rtt.min() * rel + slack_us * 1e3
    sel = np.where(rtt <= thr)[0]
    if len(sel) < min_used:
        sel = np.argsort(rtt)[:min_used]
    sel = np.sort(sel)
    A = np.vstack([dmid[sel], np.ones(len(sel))]).T
    (a, b), *_ = np.linalg.lstsq(A, hmid[sel], rcond=None)
    resid = hmid[sel] - (a * dmid[sel] + b)
    return {
        "n_samples": int(len(S)), "n_used": int(len(sel)),
        "drift_ppm": float((a / 1e3 - 1) * 1e6),
        "rtt_min_us": float(rtt.min() / 1e3), "rtt_p50_us": float(np.median(rtt) / 1e3),
        "rtt_used_max_us": float(rtt[sel].max() / 1e3),
        "resid_std_us": float(resid.std() / 1e3), "resid_maxabs_us": float(np.abs(resid).max() / 1e3),
        # each mapped instant is uncertain by at most half the RTT of the samples it rests on
        "bound_us": float(rtt[sel].max() / 2e3),
        "a": float(a), "b": float(b),
    "span_s": float((hmid[sel].max() - hmid[sel].min()) / 1e9),
    }
