"""Host end of the autonomy link: talks to the bridge over USB serial.

    from sfa.link import Link
    with Link.open("/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_<MAC>-if00") as link:
        link.takeoff()                       # waits for the vehicle's ACK (receipt, not the flight outcome)
        link.set_velocity(0.2, 0, 0, 0)      # streamed at 50 Hz until changed or stop_stream()
        link.set_sticks(0.6, 0, -0.1, 0)     # Angle-mode sticks instead (STABILIZE, throttle = direct thrust)
        ...
        link.land()

Keeping the link alive is this object's job: a velocity setpoint is re-sent at stream_hz, and while nothing is
streamed a PING goes out at heartbeat_hz. The vehicle hovers after 0.3 s without any frame and lands after 2 s,
so if this process dies the vehicle lands by itself.
"""
import threading
import time
import traceback

from . import proto


class Link:
    def __init__(self, port, stream_hz=50.0, heartbeat_hz=10.0, on_telem=None):
        self.port = port
        self.on_telem = on_telem  # called with every telemetry frame, on the reader thread
        self.stream_dt = 1.0 / stream_hz
        self.heartbeat_dt = 1.0 / heartbeat_hz
        self.telem = None
        self.bridge = None
        self._t_telem = None
        self._seq = 0
        self._sent = {}  # seq -> when it was sent, of the last 256
        self.cmd_lag = None  # [s] from sending the newest frame the vehicle has heard to knowing that it has
        self._newest = None  # (vehicle's clock [s] unwrapped, last raw t_us)
        self._fastest = []  # [(arrival, arrival - vehicle's clock)]: the smallest one of the last seconds is a frame without delay
        self._wlock = threading.Lock()
        self._acks = {}
        self._pongs = {}
        self._cv = threading.Condition()
        self._vel = None  # current setpoint (vx, vy, vz, yaw_rate) or None
        self._guide = None  # or (climb, roll, pitch, yaw)
        self._sticks = None  # or sticks (throttle, roll, pitch, yaw); at most one of the two is streamed
        self._stop = threading.Event()
        self._muted = False  # test hook: send nothing at all (simulates the host going away)
        self.rx_frames = 0
        self.callback_errors = 0  # exceptions raised by on_telem (the first is printed)
        self._threads = [threading.Thread(target=self._reader, daemon=True, name="sfa-rx"),
                         threading.Thread(target=self._sender, daemon=True, name="sfa-tx")]
        for t in self._threads:
            t.start()

    @classmethod
    def open(cls, device, **kw):
        import serial  # pyserial; imported here so tests need no serial port
        port = serial.Serial(device, 115200, timeout=0.02)
        port.reset_input_buffer()  # frames queued while nobody read are stale (seen as a burst at open, 2026-12-04)
        return cls(port, **kw)

    # ------------------------------------------------------------------ io
    def _next_seq(self):
        with self._wlock:
            self._seq = (self._seq + 1) & 0xFFFF
            self._sent[self._seq] = time.monotonic()
            self._sent.pop((self._seq - 256) & 0xFFFF, None)
            return self._seq

    def _late(self, t_us, now, window=20.0):
        """[s] how much later than the fastest frame of the last `window` s this one came. On a busy channel the radio repeats and queues:
        0.4 s late, a range of the stool was taken for one of now, and the vehicle flew on into a post (2026-12-28 21:03)."""
        raw = t_us & 0xFFFFFFFF
        if self._newest is None or (step := (raw - self._newest[1]) & 0xFFFFFFFF) > 60_000_000:  # first, or the vehicle has restarted
            self._newest, self._fastest = (0.0, raw), []
        else:
            self._newest = (self._newest[0] + step / 1e6, raw)
        off = now - self._newest[0]
        self._fastest = [q for q in self._fastest if q[0] > now - window and q[1] < off] + [(now, off)]
        return off - self._fastest[0][1]

    def mute(self, on):
        """Send nothing (no VEL, no heartbeat, no commands) while on; receiving continues. For the link-loss test."""
        self._muted = bool(on)

    def _write(self, frame):
        if self._muted:
            return
        with self._wlock:
            self.port.write(proto.cobs_encode(frame) + b"\x00")

    def _reader(self):
        d = proto.Deframer()
        while not self._stop.is_set():
            try:
                # read(n) blocks until n bytes or the timeout; asking for more than is buffered held every
                # frame for the full timeout (all pings measured 20 ms, 2026-12-04). Wait for 1, then take the rest.
                data = self.port.read(1)
                if data:
                    data += self.port.read(getattr(self.port, "in_waiting", 0))
            except Exception:  # port gone: the vehicle's failsafe takes over
                if self._stop.is_set():
                    return
                time.sleep(0.1)
                continue
            for raw in d.feed(data):
                f = proto.parse(raw)
                self.rx_frames += 1
                if f is None:  # Deframer already drops these; never let one stop the reader
                    continue
                with self._cv:
                    if f.type == "telem":
                        self._t_telem = time.monotonic()
                        f.late = self._late(f.t_us, self._t_telem)
                        self.telem = f
                        sent = self._sent.get(f.last_cmd_seq)
                        self.cmd_lag = None if sent is None else self._t_telem - sent - f.cmd_age_ms / 1000
                        if self.on_telem:
                            try:
                                self.on_telem(f)
                            except Exception:  # a broken observer must not cut the link (and the failsafe)
                                self.callback_errors += 1
                                if self.callback_errors == 1:
                                    traceback.print_exc()
                    elif f.type == "bridge":
                        self.bridge = f
                    elif f.type == "ack":
                        self._acks[(f.ref_type, f.ref_seq)] = f
                    elif f.type == "pong":
                        self._pongs[f.seq] = (f, time.monotonic_ns() // 1000)
                    self._cv.notify_all()

    def _sender(self):
        next_t = time.monotonic()
        last_any = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            vel, sticks, guide = self._vel, self._sticks, self._guide
            if guide is not None or sticks is not None or vel is not None:
                if guide is not None:
                    self._write(proto.guide(self._next_seq(), *guide))
                elif sticks is not None:
                    self._write(proto.stick(self._next_seq(), *sticks))
                else:
                    self._write(proto.vel(self._next_seq(), *vel))
                last_any = now
                next_t += self.stream_dt
            else:
                if now - last_any >= self.heartbeat_dt:
                    self._write(proto.ping(self._next_seq(), int(time.monotonic_ns() // 1000)))
                    last_any = now
                next_t = now + min(self.stream_dt, self.heartbeat_dt)
            delay = next_t - time.monotonic()
            if delay < -0.1:  # fell far behind (machine busy): do not burst to catch up
                next_t = time.monotonic()
            elif delay > 0:
                self._stop.wait(delay)

    def _wait_ack(self, ref_type, seq, timeout):
        key = (ref_type, seq)
        with self._cv:
            if not self._cv.wait_for(lambda: key in self._acks, timeout):
                return "timeout"
            return self._acks.pop(key).result_name

    # ------------------------------------------------------------------ commands
    def _action(self, act, timeout, again=None):
        """again [s]: repeat it this often until it is acknowledged (for actions that may arrive twice)."""
        seq, end = self._next_seq(), time.monotonic() + timeout
        while True:
            self._write(proto.action(seq, act))
            left = end - time.monotonic()
            r = self._wait_ack(proto.T_ACTION, seq, min(left, again) if again else left)
            if r != "timeout" or time.monotonic() >= end:
                return r

    def takeoff(self, timeout=1.0):
        return self._action(proto.ACT_TAKEOFF, timeout)

    def land(self, timeout=1.0):
        self._vel = self._sticks = self._guide = None
        return self._action(proto.ACT_LAND, timeout, again=0.1)

    def hover(self, timeout=1.0):
        self._vel = self._sticks = self._guide = None
        return self._action(proto.ACT_HOVER, timeout, again=0.1)

    def emergency(self, timeout=1.0):
        """Motors off at once (the craft falls). The only command that stops the motors in the air."""
        self._vel = self._sticks = self._guide = None
        return self._action(proto.ACT_EMERGENCY, timeout)

    def bench(self, motor, duty_pct, seconds, timeout=1.0):
        """Bench motor test, props off: motor 1..4 or proto.BENCH_ALL, 0 stops. The vehicle refuses it unless
        disarmed on the ground, and stops it 0.3 s after this Link goes quiet."""
        seq = self._next_seq()
        self._write(proto.bench(seq, motor, int(duty_pct), int(seconds * 1000)))
        return self._wait_ack(proto.T_BENCH, seq, timeout)

    def text(self, line, timeout=1.0):
        seq = self._next_seq()
        self._write(proto.text(seq, line))
        return self._wait_ack(proto.T_TEXT, seq, timeout)

    def set_velocity(self, vx, vy, vz, yaw_rate):
        """Body frame forward/right/up [m/s], yaw clockwise [rad/s]. Streamed until changed or stop_stream()."""
        if not proto.finite(vx, vy, vz, yaw_rate):
            raise ValueError("velocity must be finite")
        self._sticks = self._guide = None
        self._vel = (float(vx), float(vy), float(vz), float(yaw_rate))

    def set_sticks(self, throttle, roll, pitch, yaw):
        """Angle-mode sticks while FLYING: throttle [0, 1] is direct thrust (the caller holds the height), roll
        right / pitch nose up / yaw clockwise in [-1, 1] (tilt = stick * 30 deg, yaw rate = stick * 5 rad/s).
        Streamed until changed. The vehicle goes back to position hold 0.1 s after the stream stops
        (stop_stream(), hover(), set_velocity()), and when its estimated height exceeds 1.6 m, stays below 0.2 m for 1.5 s, or its estimated
        horizontal speed exceeds 2 m/s; after those two it refuses sticks until hover()."""
        if not proto.finite(throttle, roll, pitch, yaw):
            raise ValueError("sticks must be finite")
        self._vel = self._guide = None
        self._sticks = (float(throttle), float(roll), float(pitch), float(yaw))

    def set_guide(self, climb, roll, pitch, yaw):
        """Tilt and yaw sticks as in set_sticks(), with a climb rate [m/s] (up positive, at most 0.5 either way) that the
        vehicle's own loop holds, instead of the thrust. The same limits and the same ends as stick mode."""
        if not proto.finite(climb, roll, pitch, yaw):
            raise ValueError("guidance must be finite")
        self._vel = self._sticks = None
        self._guide = (float(climb), float(roll), float(pitch), float(yaw))

    def stop_stream(self):
        """Stop streaming velocity or sticks (heartbeat continues); the vehicle comes to a hold by itself."""
        self._vel = self._sticks = self._guide = None

    def ping(self, timeout=0.5):
        """One round trip: returns (rtt_us, offset_us) with offset = device clock - host clock at the midpoint."""
        seq = self._next_seq()
        t1 = time.monotonic_ns() // 1000
        self._write(proto.ping(seq, t1))
        with self._cv:
            if not self._cv.wait_for(lambda: seq in self._pongs, timeout):
                return None
            f, t4 = self._pongs.pop(seq)
        rtt = (t4 - t1) - (f.dev_tx_us - f.dev_rx_us)
        offset = ((f.dev_rx_us + f.dev_tx_us) / 2) - ((t1 + t4) / 2)
        return rtt, offset

    def telem_age(self):
        return None if self._t_telem is None else time.monotonic() - self._t_telem

    # ------------------------------------------------------------------ lifecycle
    def close(self):
        self._vel = self._sticks = self._guide = None
        self._stop.set()
        for t in self._threads:
            t.join(1.0)
        self.port.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
