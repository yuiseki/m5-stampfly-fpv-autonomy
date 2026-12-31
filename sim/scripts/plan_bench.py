"""A bench for the vehicle-level cases of docs/SIMULATION_PLAN.ja.md: the flight tool's own tracker, filter and phases on a vehicle whose
true path is known, with one fault at a time put in between.

Two vehicles: Model (stampfly_fpv/vehicle.py, 400 Hz, the plan's layer J) and Firmware (the vehicle's real firmware on its simulator, layer S).
Both see the gate through the same eyes: the gate's true corners projected with the camera's measured lens, 30 pictures a second, 50 ms old,
1.5 px of noise. No picture is rendered and no network runs: what the corner network does wrong is a fault to put in, not a given.

All places are in the gate's frame: u behind its plane, v to its right, w down from the opening's middle [m]. Nothing here talks to hardware."""
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from sils_laps import HALF_HEIGHT, RADIUS, World  # noqa: E402
from stampfly_fpv import config, course as C, gate_corners as GC, vehicle as V  # noqa: E402
from stampfly_fpv.deploy import StatePilot  # noqa: E402
from stampfly_fpv.env import Env  # noqa: E402
from stampfly_fpv.gate_filter import body_rot, camera_rot  # noqa: E402
from stampfly_fpv.gate_tracker import GateTracker  # noqa: E402
from stampfly_fpv.landing import LandPhase  # noqa: E402
from stampfly_fpv.runner import GatePhase, Limits, tell_orders  # noqa: E402
from stampfly_fpv.sils_link import AUTHORS_PARAMS, SilsVehicle, proto  # noqa: E402

STANDARD, LAPS = "cardboard_table_short_measured", "loop_corners_treadmill"
POLICY = HERE.parent / "checkpoints" / "state_orbit21a" / "teacher.pkl"          # flown mirrored: laps round the right side
DT, RATE, LATE, PIXELS = 0.02, 30.0, 0.05, 1.5


def _quat_to_rot_np(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat_to_euler_np(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


class Bench:
    """What both vehicles share. Faults: attributes to replace.
      lost(t): the picture taken at t never comes          bad(t, uv, use): the corners found in it, changed
      felt(t, vel): the velocity the vehicle reports, changed    said(m): the telemetry, changed
      force(t, p): an acceleration on the vehicle [m/s2], gate frame (Model only)"""

    def __init__(self, setup, seed, pitch=-5.0, careful=None):
        self.cfg = config.load(overrides=[f"setup={setup}"] + ([] if careful is None else [f"estimator.careful={str(careful).lower()}"]))
        self.rng = np.random.default_rng([seed, 41])
        self.seed, self.pitch, self.now, self.k = seed, np.radians(pitch), 0.0, 0
        self.lost, self.bad = (lambda t: False), (lambda t, uv, use: (uv, use))
        self.felt, self.said, self.force = (lambda t, vel: vel), (lambda m: m), None
        self.poses, self.rows, self.fr, self.telem = [], [], SimpleNamespace(new=None), None
        self.fr.take = lambda: (self.fr.new, setattr(self.fr, "new", None))[0]
        self.tr = GateTracker(self.cfg, lambda img: img, self.fr, clock=lambda: self.now)
        self.half = self.tr.half = self.cfg["course"]["gate_inner"] / 2
        self.f, self.passes, self.touched, self.last = self.tr.filter, [], None, None
        self.end = None

    def boxes(self, given):
        """What lies on the floor: as the set-up says (a treadmill), or as given."""
        return [tuple(b) for b in (self.cfg["course"].get("floor_boxes") or () if given is None else given)]

    # ---- what a vehicle has to give: _advance(sticks or None) -> telemetry; truth() -> p, v, body -> gate, all in the gate's frame
    def step(self, sticks=None):
        m = self._advance(sticks)
        self.now += DT
        p, v, R = self.truth()
        self.poses.append((self.now, p, R))
        m = self.said(m)
        self.telem = m
        self.tr.telemetry(m, self.now)
        while (self.k + 1) / RATE + LATE <= self.now + 1e-9:
            self.k += 1
            self._picture(self.k / RATE)
        self._watch(p)
        return m

    def _picture(self, t):
        if self.lost(t):
            return
        i = int(np.argmin([abs(x[0] - t) for x in self.poses[-12:]]))
        _, p, R = self.poses[-12:][i]
        cam = p + R @ self.f.off
        P = self.f.P_rear if cam[0] > 0 else self.f.P
        uv, z = GC.project(P, cam, R @ camera_rot(self.pitch, 0.0), self.cfg["camera"])
        use = (z > 0.05) & (uv > 0).all(1) & (uv < [639, 479]).all(1)
        uv, use = self.bad(t, uv + self.rng.normal(0, PIXELS, (8, 2)), use)
        self.fr.new = (t, self.k, (uv, np.asarray(use, float)))
        self.tr.look()

    def _watch(self, p):
        g = np.array([p[0], p[1], self.world.hgate - p[2]])
        if self.last is not None and self.last[0] < 0 <= p[0]:
            f = -self.last[0] / max(p[0] - self.last[0], 1e-9)
            c = self.last + f * (p - self.last)
            if max(abs(c[1]), abs(c[2])) < self.half:
                self.passes.append((self.now, c[1], c[2]))
        self.last = p.copy()
        if g[2] > 0.12 and self.touched is None:
            hit = self.world.touches(g)
            self.touched = hit and (hit, self.now, p.copy())

    def margin(self):
        """[m] the least room between the vehicle's hull and the frame, of all moments in the opening; below 0: it touched."""
        q = np.array([p for _, p, _ in self.poses])
        q = q[(np.abs(q[:, 0]) < self.world.depth + RADIUS) & (np.abs(q[:, 1:]).max(1) < self.world.outer + RADIUS)]
        return float(min((self.half - RADIUS - np.abs(q[:, 1])).min(), (self.half - HALF_HEIGHT - np.abs(q[:, 2])).min())) if len(q) else None

    # ---- flying
    def pilot(self):
        self.tr.hover = self.hover
        return StatePilot(str(POLICY), self.f.hgate, int(self.cfg["action"]["history"]), mirror=True)

    def gate_phase(self, laps=1, **k):
        own = dict(lane=None, no_brake=None) if laps > 1 else {}          # as scripts/fly_policy.py: these policies fly their laps without that help
        return GatePhase(self.pilot(), self.tr, self.hover, 15.0 * laps, self.half, **{**own, "laps": laps, **k})

    def land_phase(self, home, **k):
        self.tr.hover = self.hover
        return LandPhase(self.tr, self.hover, home, self.f.hgate, **{"look": True, **k})

    def fly(self, phase, until=60.0, limits=None, each=None, record=True):
        """The phase as the flight tool runs it, 50 steps a second, until it ends, the vehicle touches something, or `until` [s] from now."""
        t0 = self.now
        while self.now - t0 < until:
            why = limits(self.now, self.telem) if limits else None
            kind, out, info = ("end", why, {}) if why else phase.step(self.now, self.telem)
            if each:
                each(kind, out)
            if record and info.get("est") is not None:
                e = info["est"]
                p, v, _ = self.truth()
                self.rows.append([self.now, *p, *v, *e.p, *e.v, *e.std[:3], e.age, *(out if kind == "sticks" else [np.nan] * 4), len(self.passes), getattr(phase, "passes", 0),
                                  self.telem.pos[2]])
            if kind == "end":
                self.end = out
                return out
            assert np.isfinite(out).all(), out
            tell_orders(self.tr, self.now, out, False)
            self.step(out)
            if self.touched:
                self.end = f"touched {self.touched[0]}"
                return self.end
        self.end = "time over"
        return self.end

    ROW = ("t", "u", "v", "w", "vu", "vv", "vw", "eu", "ev", "ew", "evu", "evv", "evw", "su", "sv", "sw", "age", "thr", "roll", "pitch", "yaw", "true passes", "passes", "own z")

    def log(self):
        q = np.array(self.rows, float).reshape(-1, len(self.ROW))
        return {n: q[:, i] for i, n in enumerate(self.ROW)}


_ENVS = {}


class Model(Bench):
    """vehicle.py, in still air unless pushed, at `at` when the time begins, hovering with this heading, the filter already sure of it (it has looked for 2 s)."""

    def __init__(self, setup=STANDARD, seed=0, at=(-1.05, 0.0, 0.0), volts=None, boxes=None, look=2.0, own=(0.04, 0.02), yaw=0.0, **k):
        super().__init__(setup, seed, **k)
        if setup not in _ENVS:
            env = Env(self.cfg, randomize=False)
            env.cfg["action"]["mixer_priority"] = True                 # as the vehicle's firmware has it
            tick = jax.jit(lambda s, x, a: jax.lax.scan(lambda c, _: (lambda n: (n.replace(body=n.body.replace(vel=n.body.vel + env.ctrl_dt * a)), n.duty_ring[c.tick % n.duty_ring.shape[0]]))
                                                        (env._tick(c, x)[0]), s, None, length=env.n_ctrl))
            _ENVS[setup] = env, tick, jax.jit(env.reset)(jax.random.PRNGKey(0))
        env, self.tick, s = _ENVS[setup]
        vp = s.domain.vp                                                # the air holds it back as measured on the real one (1.1 /s), and as the filter reckons
        s = s.replace(domain=s.domain.replace(vp=vp.replace(drag_xy=jnp.asarray(1.1 * float(vp.mass), jnp.float32))))
        if volts:
            vp = s.domain.vp.replace(v_oc=jnp.asarray(volts, jnp.float32))
            vh = V.hover_voltage(vp)
            d = V.hover_duty(vp, vh)
            s = s.replace(domain=s.domain.replace(vp=vp, hover_thr=V.hover_throttle(vp)), vbat=vh, vbat_fw=vh, duty_ring=jnp.full_like(s.duty_ring, d),
                          body=s.body.replace(rotor=jnp.full(4, V.steady_omega(vp, d, vh))))
        self.world = World(self.cfg, (np.zeros(2), 0.0), 1.0, 0.0, 0.0, None, self.boxes(boxes))
        self.under = lambda u, v: float(self.world.height(np.array(u), np.array(v)))
        self.Rg, self.gp = np.asarray(C.gate_rot(s.course.yaw[0])), np.asarray(s.course.pos[0], float)
        self.gp = np.array([*self.gp[:2], -self.world.hgate])
        self.hover, self.duty = float(s.domain.hover_thr), None
        still = jnp.array([self.hover, 0.0, 0.0, 0.0])
        self.s = s.replace(stick_ring=jnp.tile(still, (s.stick_ring.shape[0], 1)),
                           body=s.body.replace(pos=jnp.asarray(self.gp + self.Rg @ np.array(at, float), jnp.float32), vel=jnp.zeros(3), quat=V.euler_to_quat(0.0, 0.0, s.course.yaw[0] + yaw)),
                           fw=V.fw_init(s.course.yaw[0] + yaw).replace(pid=s.fw.pid))
        self.own, self.height = own, None
        self.held = self.s                                              # position hold, while it looks
        while self.now < look:
            self.step(None)
        e = self.tr.state()
        assert e is not None, "the filter has not found the gate"

    def truth(self):
        b = self.s.body
        return self.Rg.T @ (np.asarray(b.pos, float) - self.gp), self.Rg.T @ np.asarray(b.vel, float), self.Rg.T @ _quat_to_rot_np(np.asarray(b.quat, float))

    def _advance(self, sticks):
        if sticks is None:
            self.s = self.held
        else:
            p, _, _ = self.truth()
            a = np.zeros(3) if self.force is None else np.asarray(self.force(self.now, p), float)
            self.s, self.duty = self.tick(self.s, jnp.asarray(sticks, jnp.float32), jnp.asarray(self.Rg @ a, jnp.float32))
        p, v, R = self.truth()
        e = _quat_to_euler_np(np.asarray(self.s.body.quat, float)) - [0.0, 0.0, float(self.s.course.yaw[0])]
        h = self.world.hgate - p[2]
        down = max(h - self.under(p[0], p[1]), 0.0) / (np.cos(e[0]) * np.cos(e[1]))
        vel = self.felt(self.now + DT, v + np.r_[self.rng.normal(0, self.own[0], 2), self.rng.normal(0, self.own[1])])
        return SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=list(e), vel=list(vel), pos=[*p[:2], -h], tof_bottom_mm=1000.0 * down,
                               gyro=list(np.asarray(self.s.body.omega, float) + self.rng.normal(0, 0.02, 3)), late=0.0)


class Firmware(Bench):
    """The real firmware: takes off, goes to `at` by velocity orders with the true place, and hovers there while the filter looks. A context
    manager. nothing: a box (u from, to, v from, to) over which the range sensor reads nothing."""

    def __init__(self, setup=STANDARD, seed=0, at=(-1.05, 0.0, 0.0), nothing=None, boxes=None, volts=None, exe=None, yaw=0.0, **k):
        super().__init__(setup, seed, **k)
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "params.txt").write_text(AUTHORS_PARAMS)
        self.world = World(self.cfg, (np.zeros(2), np.pi / 2), 1.05, 0.0, 0.0, None, self.boxes(boxes))
        self.world.write(d / "room.bin")
        env = {"SILS_EMU_PARAMS_FILE": str(d / "params.txt"), "SILS_ROOM": str(d / "room.bin"), "SILS_ACCEL_FLIGHT": "0.11", "SILS_DRAG": "1.1",
               "SILS_EMU_THRUST_EFF": "0.95"}
        if volts:                                                      # its battery, open, when it takes off: 3.3 V empty, 4.2 full
            env["SILS_EMU_BATT_INITIAL_FRAC"] = f"{(volts - 3.3) / 0.9:.3f}"
        if nothing:
            env["SILS_NOTHING"] = " ".join(f"{x:.3f}" for x in (*self.world.box(*nothing), 0.0))
        self.v = SilsVehicle(noise="n0", seed=seed + 1, env=env, mass=0.0467, exe=exe, log=str(d / "console.log"))
        self.sent, self.yaw = [], yaw
        try:
            self._rise(np.array(at, float))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.v.close()
        self.tmp.cleanup()

    def _rise(self, at):
        assert self.v.takeoff(settle=1.0), "it did not take off"
        thrust, still = [], 0
        for _ in range(900):
            p, vel, R = self.truth()
            off = at - p
            yaw = np.arctan2(R[1, 0], R[0, 0])
            go = np.clip(0.9 * off[:2], -0.3, 0.3)
            fwd, right = np.cos(yaw) * go[0] + np.sin(yaw) * go[1], -np.sin(yaw) * go[0] + np.cos(yaw) * go[1]
            self.order = proto.vel(self.v.seq(), fwd, right, float(np.clip(-1.2 * off[2], -0.3, 0.3)), float(np.clip(1.0 * (self.yaw - yaw), -0.5, 0.5)))
            self.step("vel")
            thrust.append(self.v.telem.thrust_n)
            still = still + 1 if np.abs(off).max() < 0.05 and np.linalg.norm(vel) < 0.12 else 0
            if still > 50:
                break
        assert still > 50, f"it did not come to rest there: {off.round(2)} m off"
        self.start = self.truth()[0]
        self.touched, self.passes = None, []
        self.hover = float(np.median(thrust[-50:]) / V.MAX_THRUST)
        assert self.tr.state() is not None, "the filter has not found the gate"

    def truth(self):
        t = self.v.truth
        g = self.world.gate_frame(t["pos"])
        c, s = np.cos(self.world.yaw), np.sin(self.world.yaw)
        to = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        return np.array([g[0], g[1], self.world.hgate - g[2]]), to @ np.asarray(t["vel"]), to @ _quat_to_rot_np(t["quat"])

    def _advance(self, sticks):
        """sticks: four numbers, "vel" (self.order), None (a ping: the link lives) or "cut" (nothing at all)."""
        cut = isinstance(sticks, str) and sticks == "cut"
        f = [self.order] if isinstance(sticks, str) and not cut else [] if cut else [proto.ping(self.v.seq(), 0)] if sticks is None else [proto.stick(self.v.seq(), *sticks)]
        if sticks is not None and not isinstance(sticks, str):
            self.sent.append(self.now)
        self.v.step(f, 20)
        m = self.v.telem
        m.fields["vel"] = list(self.felt(self.now + DT, np.asarray(m.vel, float)))
        m.fields["late"] = 0.0
        return m

    def act(self, action):
        self.v.step([proto.action(self.v.seq(), action)], 20)
        self.now += DT

    @property
    def state(self):
        return self.v.truth["state"]

    @property
    def mode(self):
        return self.v.truth["mode"]
