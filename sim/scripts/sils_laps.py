"""Laps on the vehicle's real firmware in the simulator (SILS), flown by the flight tool itself: fly_policy.fly() from the countdown to
the landing, with the same arguments as a real flight. Its link is the lockstep pipe to the firmware, its clock the simulator's, its
camera the renderer at the vehicle's true pose. The room is a grid of heights for the firmware's range and flow sensors (--room, --box),
and what the vehicle would touch ends the flight.

Why: the flights of 2026-12-28 failed at what a simulation of our own could not show. The vehicle's height went wrong over a bed's
edge, its velocity over a stool, and the flight tool's last three seconds before landing had never run in any simulation.

  python scripts/sils_laps.py --policy checkpoints/state_guide1/teacher.pkl --corners checkpoints/corners_home3/corners.pkl \\
      --episodes 20 -- --laps 3 --round right --turn 0.35 0.8 --hand-over 0.02 --keep 1.5 1.2 0.6 1.8

Everything after `--` goes to the flight tool. Simulation only: nothing here talks to hardware.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import cv2
import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import fly_policy as fly  # noqa: E402
from stampfly_fpv import config, course as C, picture_delays as PD, render as Rn, vehicle as V  # noqa: E402
from stampfly_fpv.deploy import StatePilot  # noqa: E402
from stampfly_fpv.env import Env  # noqa: E402
from stampfly_fpv.gate_tracker import IMAGE, GateTracker, corner_finder  # noqa: E402
from stampfly_fpv.room import Room  # noqa: E402
from stampfly_fpv.sils_link import AUTHORS_PARAMS, SilsVehicle, proto  # noqa: E402

SUB_MS = 5                 # the truth is sampled every 5 ms for the camera's poses
RADIUS, HALF_HEIGHT = 0.065, 0.03      # [m] of the vehicle, guards included


class Crash(Exception):
    pass


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def yaw_of(q):
    return float(np.asarray(V.quat_to_euler(jnp.asarray(q)))[2])


class Gate(NamedTuple):
    u: float             # [m] its middle as seen from the first gate, h above the floor; way: 1 flown as the first, -1 the other way
    v: float
    h: float
    stand: float         # [m] height of what it stands on
    way: int


class Passes:
    """Counts the passes: through the gate whose turn it is, its way, in its opening."""

    def __init__(self, world):
        self.world, self.n, self.last = world, 0, None

    def step(self, g):
        w, last = self.world, self.last
        t = w.gates[self.n % len(w.gates)]
        self.last = g
        if last is not None and (last[0] - t.u) * t.way < 0 <= (g[0] - t.u) * t.way and abs(g[1] - t.v) < w.inner and abs(g[2] - t.h) < w.inner:
            self.n += 1
        return self.n


class World:
    """Where the gate stands in the simulator's world, and what lies on the floor round it."""

    def __init__(self, cfg, start, distance, aside, turned, room=None, boxes=()):
        cc = cfg["course"]
        t = cc.get("table") or {}
        self.hgate = t["height"] + cc["gate_inner"] / 2 + cc["gate_border"] if cc.get("gate_stand") == "table" else cc["gate_height"]
        self.inner, self.outer, self.depth = cc["gate_inner"] / 2, cc["gate_inner"] / 2 + cc["gate_border"], cc["gate_depth"] / 2
        self.stool = (t.get("front", t.get("top", 0.0) / 2), t.get("height", 0.0)) if t else (0.0, 0.0)
        pair, low = cc.get("pair"), self.hgate
        self.hgate += pair["drop"] if pair else 0.0
        self.gates = [Gate(0.0, 0.0, self.hgate, self.stool[1] + (pair["drop"] if pair else 0.0), 1)]
        if pair:
            self.gates.append(Gate(0.0, pair["side"] * pair["apart"], low, self.stool[1], -1))
        p0, yaw0 = np.asarray(start[0][:2], float), start[1]
        self.yaw = yaw0 + turned
        c, s = np.cos(yaw0), np.sin(yaw0)
        self.pos = p0 + distance * np.array([c, s]) + aside * np.array([-s, c])
        self.room, self.boxes = room, list(boxes)
        self.map = None if room is None else room.heights()

    def gate_frame(self, p):
        """(u, v, h): behind the gate's plane, to its right, above the floor."""
        d = np.asarray(p[:2], float) - self.pos
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], -p[2]])

    def height(self, u, v):
        """[m] of what lies on the floor there (arrays): the room, the boxes, the gate's stand and its lower bar."""
        top = np.zeros(np.broadcast(u, v).shape)
        if self.map is not None:
            g, o, cell = self.map
            i, j = np.floor((u - o[0]) / cell).astype(int), np.floor((v - o[1]) / cell).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < g.shape[0]) & (j < g.shape[1])
            top = np.where(ok, g[np.clip(i, 0, g.shape[0] - 1), np.clip(j, 0, g.shape[1] - 1)], 0.0)
        for f, b, le, r, h in self.boxes:
            top = np.maximum(top, np.where((u > f) & (u < b) & (v > le) & (v < r), h, 0.0))
        for q in self.gates:
            top = np.maximum(top, np.where(np.hypot(u - q.u, v - q.v) < self.stool[0], q.stand, 0.0))
            bar = (np.abs(u - q.u) < self.depth) & (np.abs(v - q.v) < self.outer)
            top = np.maximum(top, np.where(bar, q.h - self.inner, 0.0))
        return top

    def write(self, path, cell=0.02, reach=3.2, spot=0.10):
        """The grid for SILS_ROOM (firmware/patches/sils-stool.patch). spot [m]: the sensors see a spot, not a point."""
        from scipy.ndimage import uniform_filter
        x0, y0 = self.pos - reach
        n = int(2 * reach / cell) + 1
        x, y = np.meshgrid(x0 + cell * np.arange(n), y0 + cell * np.arange(n), indexing="ij")
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        dx, dy = x - self.pos[0], y - self.pos[1]
        g = uniform_filter(self.height(c * dx + s * dy, -s * dx + c * dy), max(1, int(round(spot / cell))), mode="nearest")
        with open(path, "wb") as f:
            np.array([x0, y0, cell], "<f4").tofile(f)
            np.array([n, n], "<i4").tofile(f)
            g.astype("<f4").tofile(f)

    def box(self, u0, u1, v0, v1):
        """A box of the gate's frame as one along the world's axes (the gate is hardly turned)."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        q = np.array([self.pos + np.array([c * u - s * v, s * u + c * v]) for u in (u0, u1) for v in (v0, v1)])
        return q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()

    def touches(self, g):
        """What the vehicle at g = (u, v, h) touches, or None."""
        u, v, h = g
        for q in self.gates:
            if abs(u - q.u) < self.depth + RADIUS and abs(v - q.v) < self.outer + RADIUS and abs(h - q.h) < self.outer + HALF_HEIGHT:
                if not (abs(v - q.v) < self.inner - RADIUS and abs(h - q.h) < self.inner - HALF_HEIGHT):
                    return "the gate"
            if np.hypot(u - q.u, v - q.v) < self.stool[0] + RADIUS and h < q.stand + HALF_HEIGHT:
                return "the gate's stand"
        for f, b, le, r, top in self.boxes:
            if f - RADIUS < u < b + RADIUS and le - RADIUS < v < r + RADIUS and h < top + HALF_HEIGHT:
                return "a box"
        if self.room is not None and self.room.touches((u, v, h), RADIUS, HALF_HEIGHT):
            return "the room"
        return "the ceiling" if h > 2.3 else None


class SimLink:
    """The flight tool's link and clock on SILS. advance(seconds) is its sleep: the firmware runs on, the telemetry and the camera's
    pictures of that time arrive, and the truth is watched for what the vehicle touches."""

    def __init__(self, v, world, tracker, frames, draw, dom, crs, rng, a):
        self.v, self.world, self.tracker, self.frames, self.draw, self.dom, self.crs, self.rng, self.a = v, world, tracker, frames, draw, dom, crs, rng, a
        self.t0 = v.truth["t"]
        self.stream, self.once, self.cmd_lag, self.telem = None, [], 0.02, v.telem
        self.poses, self.k, self.trace = [], 0, []
        self.count, self.passes, self.flying, self.landing = Passes(world), 0, False, False
        self.Rg, self.gp = np.asarray(C.gate_rot(crs.yaw[0])), np.asarray(crs.pos[0])
        self.late, self.burst, self.queue, self.acks = 0.0, (0.0, 0.0), [], {}
        self.fixes, self.n_fix = [], 0
        self.pictures = None
        if a.delays:                          # from anywhere in the real flights on
            d = PD.measured(a.delays)
            self.pictures = PD.PictureQueue(d, fps=41.0, work=a.work, decode=PD.DECODE, start=int(np.random.default_rng([a.seed, a.episode, 14]).integers(len(d))))
        self.jump, self.jump_rng = np.zeros(2), np.random.default_rng([a.seed, a.episode, 13])
        self.wander, self.wander_rng = np.zeros(2), np.random.default_rng([a.seed, a.episode, 9])
        self._pose()

    # ---- time
    @property
    def t(self):
        return self.v.truth["t"] - self.t0

    def time(self):
        return self.t

    def sleep(self, seconds):
        for _ in range(max(1, int(round(seconds / 0.02)))):
            self._step()

    def _pose(self):
        tr = self.v.truth
        g = self.world.gate_frame(tr["pos"])
        p = self.gp + self.Rg @ np.array([g[0], g[1], self.world.hgate - g[2]])       # the gate's centre is as high in both
        q = np.asarray(V.quat_mul(jnp.asarray(qz(float(self.crs.yaw[0]) - self.world.yaw)), jnp.asarray(tr["quat"])))
        self.poses.append((self.t, p, q))
        return g

    def _step(self):
        v = self.v
        out, self.once = list(self.once), []
        if self.stream is not None:
            kind, val = self.stream
            out.append(getattr(proto, kind)(v.seq(), *val))
        elif not out:
            out.append(proto.ping(v.seq(), 0))
        got = []
        for i in range(20 // SUB_MS):
            v.step(out if i == 0 else (), SUB_MS)
            got += v.frames
            g = self._pose()
            self._watch(g)
        now = self.t
        if self.a.late and now > self.burst[1] and self.rng.random() < 0.02 / self.a.late[0]:
            self.burst = (now, now + self.rng.uniform(0.5, 1.5))
        part = float(np.clip(min(now - self.burst[0], self.burst[1] - now) / 0.25, 0, 1)) if self.burst[1] > now else 0.0
        for f in got:
            if f.type == "telem":
                self.jump = self.jump * np.exp(-1 / 3) + self.a.flow_jumps * np.sqrt(1 - np.exp(-2 / 3)) * self.jump_rng.normal(0, 1, 2)
                if self.a.flow_wander:
                    sd, tau = self.a.flow_wander
                    keep = np.exp(-0.02 / tau)
                    self.wander = self.wander * keep + sd * np.sqrt(1 - keep ** 2) * self.wander_rng.normal(0, 1, 2)
                f.fields["vel"] = (f.vel[0] + self.jump[0] + self.wander[0], f.vel[1] + self.jump[1] + self.wander[1], f.vel[2])
                self.queue.append((now, f))
            elif f.type == "ack":
                self.acks[(f.ref_type, f.ref_seq)] = f
        while self.queue and self.queue[0][0] + part * (self.a.late[1] if self.a.late else 0.0) <= now + 1e-9:
            sent, f = self.queue.pop(0)
            f.fields["late"] = 0.0 if self.a.late_unknown else now - sent
            self.telem = f
            self.tracker.telemetry(f)
        self._map(now)
        self._camera(now)
        while self.poses[0][0] < now - 2.0:                          # (one picture came 1.5 s late)
            del self.poses[:50]

    def _watch(self, g):
        st = self.v.truth["state"]
        self.flying = self.flying or st == "FLYING"
        self.trace.append((self.t, *g, st))
        self.passes = self.count.step(g)
        hit = self.world.touches(g) if self.flying and st not in ("IDLE_GROUND", "IDLE_HELD") and g[2] > 0.12 else None
        if hit:
            raise Crash(f"touched {hit} at {g[0]:+.2f} {g[1]:+.2f}, {g[2]:.2f} m up, after {self.passes} passes")
        if self.flying and st in ("IDLE_GROUND", "IDLE_HELD") and not self.landing:
            raise Crash(f"the vehicle stopped flying by itself at {g[0]:+.2f} {g[1]:+.2f}, {g[2]:.2f} m up, after {self.passes} passes")

    def _map(self, now):
        """Positions as from pictures matched against a map of the room (--map-fix, as in closed_loop_gate.py): of then, heard later."""
        if not self.a.map_fix:
            return
        rate, late, sd, miss = self.a.map_fix
        while (self.n_fix + 1) / rate <= now:
            self.n_fix += 1
            t = self.n_fix / rate
            if np.random.default_rng([self.a.seed, self.a.episode, 11, int(t / 0.3)]).random() < miss:         # it fails for 0.3 s at a time
                continue
            _, p, q = min(self.poses, key=lambda x: abs(x[0] - t))
            cam = p + np.asarray(V.quat_to_rot(jnp.asarray(q))) @ self.cam_at
            rng = np.random.default_rng([self.a.seed, self.a.episode, 12, self.n_fix])
            self.fixes.append((t + late, t, self.Rg.T @ (cam - self.gp) + rng.normal(0, sd, 3)))
        while self.fixes and self.fixes[0][0] <= now:
            _, t, where = self.fixes.pop(0)
            self.tracker.filter.position(t, where)

    def _camera(self, now):
        fps, lat = 41.0, float(self.dom.cam_latency) + self.a.extra_latency
        new = looked = None
        while not self.pictures and (self.k + 1) / fps + lat <= now:
            self.k += 1
            if self.rng.random() < max(float(self.dom.frame_drop), 1.0 - self.a.keep_frames):
                continue
            looked = self.k
        if self.pictures:
            looked = (self.pictures.done(now) or [None])[-1]
            self.k = self.pictures.i
        if looked is not None:
            t = looked / fps
            ts = np.array([p[0] for p in self.poses])
            i = int(np.clip(np.searchsorted(ts, t), 1, len(self.poses) - 1))
            (ta, pa, qa), (tb, pb, qb) = self.poses[i - 1], self.poses[i]
            f = 0.0 if tb == ta else float(np.clip((t - ta) / (tb - ta), 0, 1))
            qq = qa + f * (np.sign(qa @ qb) * qb - qa)
            new = (t, pa + f * (pb - pa), qq / np.linalg.norm(qq))
        if new is None:
            return
        img = self.draw(jnp.asarray(new[1]), jnp.asarray(new[2]), self.dom, self.crs)
        small, _, _ = Rn.true_pipeline(np.asarray(img)[None], float(self.dom.brightness), float(self.dom.contrast), float(self.dom.noise_std), IMAGE, rng=self.rng)
        self.frames.new, self.frames.received = (new[0], self.k, small), self.frames.received + 1
        self.tracker.look()
        if self.a.frames_dir and self.k % 4 == 0:
            pic = cv2.resize(cv2.cvtColor((np.clip(small, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (320, 240))
            cv2.imwrite(str(Path(self.a.frames_dir) / f"{self.a.episode:03d}_{self.k:05d}.jpg"), pic)

    # ---- the link, as host/sfa/link.py
    def _action(self, act, timeout=1.0):
        seq = self.v.seq()
        self.once.append(proto.action(seq, act))
        for _ in range(int(timeout / 0.02)):
            self._step()
            if (proto.T_ACTION, seq) in self.acks:
                return self.acks.pop((proto.T_ACTION, seq)).result_name
        return "timeout"

    def takeoff(self):
        return self._action(proto.ACT_TAKEOFF)

    def hover(self):
        self.stream = None
        return self._action(proto.ACT_HOVER)

    def land(self):
        self.stream, self.landing = None, True
        return self._action(proto.ACT_LAND)

    def emergency(self):
        self.stream, self.landing = None, True
        return self._action(proto.ACT_EMERGENCY)

    def set_velocity(self, vx, vy, vz, yaw):
        self.stream = ("vel", (vx, vy, vz, yaw))

    def set_guide(self, climb, roll, pitch, yaw):
        self.stream = ("guide", (climb, roll, pitch, yaw))

    def set_sticks(self, *s):
        self.stream = ("stick", s)

    def ping(self, timeout=0.1):
        self._step()
        return 0.005


def lasting(find, sd, tau, rng, clock):
    """The corner network with errors that last: every corner off by sd [px], each axis, for about tau [s]. A filter that takes the errors of its
    pictures for independent grows surer with every one of them, and no better."""
    off, last = rng.normal(0, sd, (8, 2)), [None]

    def look(img):
        nonlocal off
        uv, conf = find(img)
        now = clock()
        keep = 1.0 if last[0] is None else np.exp(-max(now - last[0], 0.0) / tau)
        last[0], off = now, off * keep + sd * np.sqrt(1 - keep ** 2) * rng.normal(0, 1, (8, 2))
        return uv + off, conf
    return look


def episode(a, cfg, env, draw, reset, find, ep, tool_args):
    rng = np.random.default_rng([a.seed, ep])
    s = reset(jax.random.PRNGKey(1000 * a.seed + ep))
    dom, crs = s.domain, s.course
    if env.pair:                                                     # the second gate where it is in the world, to the millimetre
        pair, R0 = cfg["course"]["pair"], C.gate_rot(crs.yaw[0])
        crs = crs.replace(pos=crs.pos.at[1].set(crs.pos[0] + R0 @ jnp.array([0.0, pair["side"] * pair["apart"], pair["drop"]])), yaw=crs.yaw.at[1].set(crs.yaw[0] + jnp.pi))
    if a.camera_pitch:
        dom = dom.replace(cam_pitch=jnp.asarray(np.radians(rng.uniform(*a.camera_pitch)), jnp.float32))
    distance, aside, turned = rng.uniform(*a.start_distance), -rng.uniform(*a.start_aside), np.radians(rng.uniform(-a.start_turned, a.start_turned))
    room = Room.load(a.room) if a.room else None
    with tempfile.TemporaryDirectory() as tmp:
        params = Path(tmp) / "params.txt"
        params.write_text(AUTHORS_PARAMS if a.mass else "altitude.vel.kp 0.24\neskf.gate.tof_innov 0.7\n")
        # the firmware starts at the world's origin, heading along +y
        world = World(cfg, (np.zeros(2), np.pi / 2), distance, aside, turned, room, a.box)
        world.write(Path(tmp) / "room.bin")
        e = {"SILS_EMU_PARAMS_FILE": str(params), "SILS_ROOM": str(Path(tmp) / "room.bin")}
        nothing = []
        if rng.random() < a.stray:                                   # behind the stand the real sensor read 3 to 7 cm, or nothing
            nothing += [*world.box(0.18, rng.uniform(0.30, 0.45), -0.2, 0.2), 0.045]
        for b in a.nothing:
            nothing += [*world.box(*b[:4]), b[4]]
        if nothing:
            e["SILS_NOTHING"] = " ".join(f"{x:.3f}" for x in nothing)
        if a.accel_flight:
            e["SILS_ACCEL_FLIGHT"] = f"{a.accel_flight:.3f}"
        if a.drag:
            e["SILS_DRAG"] = f"{a.drag:.3f}"
        if a.yaw_torque:
            e["SILS_YAW"] = f"{np.random.default_rng([a.seed, ep, 7]).uniform(*a.yaw_torque):.6f}"
        if a.thrust_eff:
            e["SILS_EMU_THRUST_EFF"] = f"{rng.uniform(*a.thrust_eff):.3f}"
        frames = SimpleNamespace(new=None, received=0, bad=0, take=None)
        frames.take = lambda: (frames.new, setattr(frames, "new", None))[0]
        out = dict(ep=ep, ok=False, passes=0, distance=round(distance, 2), aside=round(aside, 2), turned=round(float(np.degrees(turned)), 1),
                   camera_pitch=round(float(np.degrees(dom.cam_pitch)), 1))
        with SilsVehicle(noise=a.noise, seed=1000 * a.seed + ep, env=e, log=str(Path(tmp) / "console.log"), mass=a.mass) as v:
            v.idle(4.0)
            clock = [None]
            if a.corner_wander:
                find = lasting(find, *a.corner_wander, np.random.default_rng([a.seed, ep, 10]), lambda: clock[0].t)
            tracker = GateTracker(cfg, find, frames, clock=lambda: clock[0].t)
            tracker.half = cfg["course"]["gate_inner"] / 2
            SimLink.cam_at = np.asarray(cfg["vehicle"]["camera"]["position"], float)
            link = SimLink(v, world, tracker, frames, draw, dom, crs, rng, a)
            clock[0] = link
            ta = fly.parse_args(["--port", "sils", "--gate-policy", a.policy, "--corners", a.corners, "--setup", a.setup, "--i-have-approval", *tool_args])
            pilot = StatePilot(ta.gate_policy, tracker.filter.hgate, int(cfg["action"]["history"]), height_gains=ta.height_gains, mirror=ta.mirror)
            pilot.aside, pilot.above = ta.aside, ta.above
            fake = SimpleNamespace(monotonic=link.time, time=link.time, sleep=link.sleep, strftime=__import__("time").strftime)
            real, run = fly.time, fly.run_phase
            fly.time = fake
            log = fly.Log(Path(a.out) / f"{ep:03d}-tool.csv") if a.out else SimpleNamespace(row=lambda *_, **__: None, close=lambda: None)
            log.link = link
            fly.run_phase = lambda *p, **k: run(*p, **{"clock": link.time, "sleep": link.sleep, **k})
            said = io.StringIO()
            try:
                with contextlib.redirect_stdout(said):
                    rc = fly.fly(ta, link, pilot, frames, log, [0], tracker)
                for _ in range(100):                                 # what it does when the tool has gone
                    link._step()
                g, st = world.gate_frame(v.truth["pos"]), v.truth["state"]
                result = [ln for ln in said.getvalue().splitlines() if ln.startswith("result:")]
                out.update(why=result[-1][8:] if result else f"rc {rc}", state=st, end=[round(float(x), 2) for x in g])
                aim = ta.land_at or (-1.05, 0.0)                     # where it was told to come down, or where it began
                home = st == "IDLE_GROUND" and g[2] < 0.1 and abs(g[0] - aim[0]) < 0.35 and abs(g[1] - aim[1]) < 0.3
                out["ok"] = bool(link.passes >= ta.laps and home)
                if link.passes >= ta.laps and not home:
                    out["why"] += f"; not home: {st} at {g[0]:+.2f} {g[1]:+.2f}, {g[2]:.2f} m up"
            except Crash as c:
                out.update(why=str(c), state=v.truth["state"])
            except RuntimeError as c:                                # the simulator went away
                out.update(why=f"SILS: {c}")
            finally:
                fly.time, fly.run_phase = real, run
                log.close()
            out.update(passes=link.passes, seconds=round(link.t, 1), said=said.getvalue().splitlines()[-12:] if a.verbose or not out["ok"] else [],
                       events=[(w, round(t, 2), round(r, 2)) for w, t, r in tracker.filter.events])
            if a.out:
                np.save(Path(a.out) / f"{ep:03d}-truth.npy", np.array([(t, u, vv, h) for t, u, vv, h, _ in link.trace][::2], np.float32))
    return out


def main():
    argv = sys.argv[1:]
    tool = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--policy", required=True)
    ap.add_argument("--corners", required=True)
    ap.add_argument("--setup", default="loop_milk_carton_treadmill")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--accel-flight", type=float, default=0.11, help="what the accelerometers read too much downwards while the motors run [m/s^2] (firmware/patches/sils-accel-flight.patch)")
    ap.add_argument("--drag", type=float, default=1.1, help="[1/s] the air holds the vehicle back by this much times its speed; the real one: about 1.1 (firmware/patches/sils-drag.patch)")
    ap.add_argument("--noise", default="n0", help="of the simulated sensors: off, n0, n1, n2 (the ecosystem's emu_main.cpp). With n1 and n2 the motor commands jump by 250 of 1000 "
                    "from row to row and hit the limit 8 to 18 %% of the time; in six real flights by 19 to 38, and 0 to 1 %%: n0 has 35 to 45")
    ap.add_argument("--flow-jumps", type=float, default=0.15, help="[m/s] std of an error of the vehicle's horizontal velocity that lasts 0.06 s (as measured on a real flight; as in closed_loop_gate.py)")
    ap.add_argument("--room", help="what lies on the floor and stands in the room (stampfly_fpv/room.py), in the gate's frame, without the gate and its stand")
    ap.add_argument("--box", type=float, nargs=5, action="append", default=[], metavar=("FRONT", "BACK", "LEFT", "RIGHT", "HEIGHT"),
                    help="[m] something lies here, in the gate's frame (a treadmill under the gate: -0.6 0.7 -0.36 0.27 0.13)")
    ap.add_argument("--stray", type=float, default=0.6, help="share of the flights in which the range sensor reads 4.5 cm or nothing just behind the stand")
    ap.add_argument("--nothing", type=float, nargs=5, action="append", default=[], metavar=("FRONT", "BACK", "LEFT", "RIGHT", "RANGE"),
                    help="[m] in this box of the gate's frame the range sensor reads RANGE, and nothing every fourth time (0: nothing at all)")
    ap.add_argument("--start-distance", type=float, nargs=2, default=[0.95, 1.15], help="[m] where the pilot puts the vehicle down, in front of the gate")
    ap.add_argument("--start-aside", type=float, nargs=2, default=[0.08, 0.33], help="[m] and to the right of its axis (2026-12-28: 0.03 to 0.33 when the policy took over)")
    ap.add_argument("--start-turned", type=float, default=6.0, help="[deg] and turned away from it, at most")
    ap.add_argument("--camera-pitch", type=float, nargs=2, help="[deg] the camera looks this far down (negative): -25 -4. Default: as the set-up randomizes it")
    ap.add_argument("--mass", type=float, default=0.0467, help="[kg] of the vehicle: the author's with the XIAO. 0: the stock vehicle, 37 g, which hovers at 48 %% "
                    "of full thrust instead of 75 and answers the same throttle half as strongly again (all results before 2026-12-31 are from it)")
    ap.add_argument("--thrust-eff", type=float, nargs=2, default=[0.92, 0.98], help="the motors' thrust, 1: nominal; with this mass 0.94 hovers as the real one")
    ap.add_argument("--yaw-torque", type=float, nargs=2, help="[N m] a constant torque that turns the vehicle to the left; the real one: 2e-4 to 6e-4 (firmware/patches/sils-yaw.patch)")
    ap.add_argument("--late", type=float, nargs=2, metavar=("EVERY", "DELAY"), help="[s] [s] now and then the telemetry comes up to DELAY late for 0.5 to 1.5 s")
    ap.add_argument("--late-unknown", action="store_true", help="... and the flight tool is not told how late")
    ap.add_argument("--delays", default=str(PD.MEASURED), help="how late every picture comes, as on 25 real flights (stampfly_fpv/picture_delays.py). '': all "
                    "equally late, by --extra-latency, and --keep-frames of them")
    ap.add_argument("--work", type=float, default=PD.WORK, help="[s] with --delays: corners and filter for one picture; the default is the Raspberry Pi 5's")
    ap.add_argument("--extra-latency", type=float, default=0.049, help="[s] without --delays: of the pictures, on top of the set-up's. So they are 94 ms old (median) when the policy "
                    "first uses them, as in 22 real flights on the Raspberry Pi 5")
    ap.add_argument("--keep-frames", type=float, default=0.70, help="share of the camera's pictures the flight tool gets to look at (29 of 41 a second in the real flights)")
    ap.add_argument("--flow-wander", type=float, nargs=2, metavar=("SD", "TIME"), help="[m/s] a slow error of the velocity the vehicle reports, each axis, and how long it "
                    "lasts [s]. In the laps of the flight of 2026-12-31 the velocity was 0.28 m/s off (rms) against a map of the room, here 0.13 without this")
    ap.add_argument("--corner-wander", type=float, nargs=2, metavar=("SD", "TIME"), help="[px of 640] errors of the corners that last, each corner and axis, and for how long "
                    "[s]. On the flight of 2026-12-31 the part that lasted for 1 to 3 s was 4 to 9 px, the map's own errors included")
    ap.add_argument("--map-fix", type=float, nargs=4, metavar=("RATE", "LATE", "SD", "MISS"), help="positions from a map of the room: [1/s] [s] [m] and the share "
                    "of 0.3 s stretches without any (as measured: 5 0.28 0.02 0.10)")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--out", help="directory: summary.json, and per flight the tool's own log and the true path")
    ap.add_argument("--frames-dir", help="write every fourth picture here")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    cfg = config.load(overrides=[f"setup={a.setup}", *a.override])
    env = Env(cfg, randomize=True)
    xy = Rn.pixel_rays(cfg["camera"], 640, 480)
    draw = jax.jit(lambda p, q, d, c: Rn.render_rays(xy, p, q, d, c, env.boxes, env.room, images=env.wall_images, bg=env.background)[0].reshape(480, 640, 3))
    reset = jax.jit(env.reset)
    find = corner_finder(a.corners, cfg["camera"])
    for d in (a.out, a.frames_dir):
        if d:
            os.makedirs(d, exist_ok=True)
    results = []
    for ep in range(a.first, a.first + a.episodes):
        a.episode = ep
        r = episode(a, cfg, env, draw, reset, find, ep, tool)
        results.append(r)
        print(json.dumps(r), flush=True)
        if a.out:
            json.dump(dict(args=argv, results=results), open(Path(a.out) / "summary.json", "w"), indent=1)
    n = len(results)
    print(f"{sum(r['ok'] for r in results)} of {n} flew their laps and landed where they started; passes: "
          f"{dict(sorted({k: sum(r['passes'] == k for r in results) for k in {r['passes'] for r in results}}.items()))}")


if __name__ == "__main__":
    main()
