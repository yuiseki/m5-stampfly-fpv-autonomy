"""The exploring cases of docs/SIMULATION_PLAN.ja.md: they measure where something begins to go wrong; nothing here is passed or failed.

  python scripts/plan_explore.py --out <directory> [--only W02 X04] [--seeds 10]

One JSON file per case and layer: every flight with its seed and its faultless twin, the failed ones too. Simulation only."""
import argparse
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tests"), str(HERE.parents[1] / "host" / "tests")]
import plan_bench as B  # noqa: E402
from stampfly_fpv import config, gate_corners as GC, vehicle as V  # noqa: E402
from stampfly_fpv.gate_filter import N, GateFilter, body_rot, camera_rot  # noqa: E402

LAND = (-1.05, 0.30)


def bench(layer, setup, seed, **k):
    return B.Model(setup, seed, **k) if layer == "J" else B.Firmware(setup, seed, **k)


def told(b, why, laps):
    """What there is to say about a flight."""
    L = b.log()
    err = np.c_[L["eu"] - L["u"], L["ev"] - L["v"], L["ew"] - L["w"]]
    at = int(np.argmax(np.abs(err[:, 1])))
    return dict(why=why, ok=bool(len(b.passes) >= laps and not b.touched and why.startswith("through the gate")), passes=len(b.passes), counted=int(L["passes"][-1]),
                touched=b.touched and [b.touched[0], round(b.touched[1] - L["t"][0], 2), *b.touched[2].round(2).tolist()],
                margin_mm=None if b.margin() is None else round(1000 * b.margin()), off_at_gate_mm=[[round(1000 * float(x)) for x in q[1:]] for q in b.passes],
                worst_side_error_m=round(float(np.abs(err[:, 1]).max()), 3), worst_side_error_at=[round(float(L["t"][at] - L["t"][0]), 2), round(float(L["u"][at]), 2)],
                worst_height_error_m=round(float(np.abs(err[:, 2]).max()), 3), worst_jump_m=round(float(np.linalg.norm(np.diff(np.c_[L["eu"], L["ev"], L["ew"]], axis=0), axis=1).max()), 3),
                tilt_step=round(float(np.nanmax(np.abs(np.diff(np.c_[L["roll"], L["pitch"]], axis=0))) * 30), 1), seconds=round(float(L["t"][-1] - L["t"][0]), 2))


def flown(layer, setup, seed, laps=1, fault=None, wait=None, bench_args=None, look=None, **phase):
    """One flight. fault(b, t0): puts it in; look(b, record): adds to what is said of it."""
    try:
        b = bench(layer, setup, seed, **(bench_args or {}))
    except AssertionError as e:
        return dict(why=f"not started: {e}", ok=False, passes=0)
    try:
        f = b.gate_phase(laps, wait=wait, **phase)
        if fault:
            fault(b, b.now)
        waits = []
        why = b.fly(f, 20.0 * laps, each=lambda kind, out: waits.append((b.now, *b.truth()[0][:2])) if f.waiting is not None else None)
        r = told(b, why, laps)
        r.update(seed=seed, waited_s=round(0.02 * len(waits), 2), waited_at=[round(float(x), 2) for x in waits[0][1:]] if waits else None)
        if look:
            look(b, r)
        return r
    finally:
        if layer == "S":
            b.close()


def side(b, t0=0.0):
    L = b.log()
    return L["t"], L["u"], L["v"]


# ---------------------------------------------------------------------------------------------- the cases: layer, seeds -> {name: [flights]}
def M06(layer, seeds):
    """Three different pictures that are wrong by the same 0.30 m."""
    out = {"right": [], "wrong": []}
    for seed in seeds:
        for name, off in (("right", 0.0), ("wrong", -0.30)):
            b = B.Model(B.LAPS, seed)
            b.bad = lambda t, uv, use, gone=b.now: (uv, use & (t <= gone))        # pictures, but no corner in them
            f, rows, sent, t0 = b.gate_phase(1), [], 0, b.now
            for i in range(60):
                kind, s, _ = f.step(b.now, b.telem)
                if kind == "end":
                    break
                B.tell_orders(b.tr, b.now, s, False)
                b.step(s)
                if b.now - t0 > 0.2 and i % 5 == 0:             # ten a second, 0.1 s old
                    t, p, R = min(b.poses, key=lambda x: abs(x[0] - (b.now - 0.1)))
                    wrong = b.now - t0 > 0.6 and sent < 3
                    sent += wrong
                    b.tr.position(t, p + R @ b.f.off + b.rng.normal(0, 0.01, 3) + [off * wrong, 0.0, 0.0])
                e = b.tr.state(b.now)
                rows.append([b.now - t0, *(e.p - b.truth()[0]), *e.std[:3], *s[1:3]])
            q = np.array(rows)
            out[name].append(dict(seed=seed, worst_jump_m=round(float(np.abs(np.diff(q[:, 1])).max()), 3), error_u_m=round(float(np.abs(q[:, 1]).max()), 3), error_u_after_m=round(float(abs(q[-1, 1])), 3),
                                  sd_u_m=[round(float(q[:, 4].min()), 3), round(float(q[:, 4].max()), 3)], tilt_step_deg=round(float(np.abs(np.diff(q[:, 7:9], axis=0)).max() * 30), 1)))
    return out


def M09(layer, seeds):
    """Three right positions heard in the order 1, 3, 2."""
    from test_gate_filter import hovering
    out = {"in order": [], "1, 3, 2": []}
    for seed in seeds:
        noise = np.random.default_rng(seed).normal(0, 0.02, (3, 3))
        for name, order in (("in order", (0, 1, 2)), ("1, 3, 2", (0, 2, 1))):
            f, fixes = hovering([-0.60, 0.0, 0.0], sd=0.05), []
            f.t = 0.3
            for i in order:
                f.position(0.1 * i, np.array([-0.60, 0.0, 0.0]) + noise[i] + f.off)
                fixes.append(f.last_fix)
            out[name].append(dict(seed=seed, p=f.x[:3].round(5).tolist(), sd=np.sqrt(np.diag(f.C)[:3]).round(5).tolist(), last_fix=fixes, goes_back=bool((np.diff(fixes) < 0).any())))
    for x, y in zip(*out.values()):
        y["place_apart_mm"], y["sd_apart_mm"] = (round(1000 * float(np.abs(np.subtract(x[k], y[k])).max()), 3) for k in ("p", "sd"))
        x["place_apart_mm"] = x["sd_apart_mm"] = 0.0
    return out


def V06(layer, seeds):
    """Every corner 8 px to the right, in one picture or in 15 on end, from 0.8 m before the gate on."""
    def fault(n):
        def put(b, t0):
            left = [n]

            def bad(t, uv, use):
                if left[0] > 0 and b.truth()[0][0] > -0.8:
                    left[0] -= 1
                    return uv + [8.0, 0.0], use
                return uv, use
            b.bad = bad
        return put
    return {name: [flown(layer, B.STANDARD, s, fault=f) for s in seeds] for name, f in (("none", None), ("1 picture", fault(1)), ("15 pictures", fault(15)))}


def V07(layer, seeds):
    """At the start the inner square is taken for the outer one."""
    out = {"right": [], "swapped": []}
    cfg = config.load(overrides=[f"setup={B.STANDARD}"])
    for seed in seeds:
        for name in out:
            f, rng, p = GateFilter(cfg), np.random.default_rng(seed), np.array([-1.05, 0.05, 0.0])
            R = body_rot(0, 0, 0)
            uv, _ = GC.project(f.P, p + R @ f.off, R @ camera_rot(-0.09, 0.0), f.cam)
            first, seen = None, []
            for i in range(150):
                t = 0.02 * i
                f.telemetry(t, np.zeros(3), np.zeros(3), f.hgate)
                if i % 2:
                    q = uv + rng.normal(0, 1.5, (8, 2))
                    if name == "swapped" and first is None:
                        q = np.r_[q[4:], q[:4]]
                    f.frame(t - 0.02, q, np.ones(8, bool))
                    if f.ready and first is None:
                        got = f._predict_uv(f.x, (0.0, 0.0, 0.0))
                        got = got[0] if isinstance(got, tuple) else got
                        first = t, float(f.x[0] - p[0]), float(np.sqrt(np.mean((np.asarray(got)[:8] - q) ** 2)))
                if first:
                    seen.append((t - first[0], abs(f.x[0] - p[0]) if f.ready else np.nan))
            ok = next((round(float(t), 2) for t, e in seen if e < 0.05), None) if seen else None
            out[name].append(dict(seed=seed, started_s=first and round(first[0], 2), depth_error_m=first and round(first[1], 3), residual_px=first and round(first[2], 1),
                                  right_after_s=ok, depth_error_at_the_end_m=round(float(f.x[0] - p[0]), 3) if f.ready else None))
    return out


def second_lap(where, seconds):
    """No picture for so long on the second lap, from there on."""
    def put(b, t0):
        since = [None]

        def lost(t):
            p, v, _ = b.truth()
            if since[0] is None and len(b.passes) == 1 and p[0] < -0.02 and v[0] > 0 and where(p):
                since[0] = t
            return since[0] is not None and t < since[0] + seconds
        b.lost = lost
    return put


FAR, NEAR = (lambda p: -1.0 < p[0] and abs(p[1]) < 0.6), (lambda p: -0.35 < p[0] and abs(p[1]) < 0.3)


def V10(layer, seeds):
    """1.3 s without pictures on the second lap, from 1 m before the gate or from just before the opening; with and without the wait."""
    out = {}
    for w in (None, 0.3):
        for name, f in (("none", None), ("from 1 m", second_lap(FAR, 1.3)), ("from 0.35 m", second_lap(NEAR, 1.3))):
            out[f"{name}, wait {w}"] = [flown(layer, B.LAPS, s, 2, f, w) for s in seeds]
    return out


def wind(a, seconds, u=-0.8):
    def put(b, t0):
        since = [None]

        def force(t, p):
            if since[0] is None and p[0] >= u:
                since[0] = t
            return [0.0, a, 0.0] if since[0] is not None and t < since[0] + seconds else [0.0, 0.0, 0.0]
        b.force = force
    return put


def speed(b, r):
    L = b.log()
    i = L["u"] > -0.85
    r["side_speed_mps"] = round(float(np.abs(L["vv"][i]).max()), 3)
    r["side_way_m"] = round(float(np.abs(L["v"][i & (L["u"] < 0.02)]).max()), 3)
    r["tilt_deg"] = round(float(np.nanmax(np.abs(np.c_[L["roll"], L["pitch"]])) * 30), 1)


def W02(layer, seeds):
    """A push of 0.2 m/s to the side within 0.4 s, from 0.8 m before the gate on; and stronger ones, up to where it fails."""
    return {f"{a:+.1f} m/s2 for 0.4 s": [flown(layer, B.STANDARD, s, fault=wind(a, 0.4) if a else None, look=speed) for s in seeds] for a in (0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0)}


def W03(layer, seeds):
    """The same push within 0.1 s."""
    return {f"{a:+.1f} m/s2 for 0.1 s": [flown(layer, B.STANDARD, s, fault=wind(a, 0.1) if a else None, look=speed) for s in seeds] for a in (0.0, 2.0, -2.0, 4.0, -4.0, 8.0, -8.0)}


def drift(b, size, start, rise=2.0, end=np.inf):
    b.felt = lambda t, vel: np.asarray(vel) + [0.0, size * np.clip((t - start()) / rise, 0, 1) * (t < end) if start() is not None else 0.0, 0.0]


def W04(layer, seeds):
    """The reported sideways velocity goes wrong by 0.2 m/s within 2 s; corners are away from 1 to 3 s and then back."""
    out = {}
    for name, size in (("none", 0.0), ("0.2 m/s", 0.2), ("0.4 m/s", 0.4)):
        out[name] = []
        for s in seeds:
            b = B.Model(B.LAPS, s)
            t0, e = b.now, []
            drift(b, size, lambda: t0)
            b.bad = lambda t, uv, use, t0=t0: (uv, use & (not t0 + 1.0 < t < t0 + 3.0))
            still = (b.hover, 0.0, 0.0, 0.0)
            for _ in range(250):
                B.tell_orders(b.tr, b.now, still, False)
                b.step(None)
                x = b.tr.state(b.now)
                e.append((b.now - t0, x.p[1] - b.truth()[0][1], x.v[1]))
            q = np.array(e)
            at = lambda t: q[int(np.argmin(abs(q[:, 0] - t)))]                      # noqa: E731
            out[name].append(dict(seed=s, error_before_m=round(float(at(1.0)[1]), 3), error_after_2s_without_corners_m=round(float(at(3.0)[1]), 3), error_0_5s_later_m=round(float(at(3.6)[1]), 3),
                                  speed_left_mps=round(float(at(3.6)[2]), 3), error_at_the_end_m=round(float(q[-1, 1]), 3)))
    return out


def W05(layer, seeds):
    """The floor rises by 0.1 m/s for 3 s, or by 0.3 m at once, under a vehicle that stays 1 m up. C: the vehicle's own reading of it; J: the filter's."""
    out = {}
    floors = {"slope": lambda t: 0.1 * np.clip(t - 2.0, 0, 3), "step": lambda t: 0.3 * (t >= 2.0)}
    if layer == "C":
        from test_floor_step import WRAP, HEADER
        F = ctypes.c_float
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "w.cpp").write_text(WRAP % HEADER)
            subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-o", f"{d}/w.so", f"{d}/w.cpp"], check=True)
            lib = ctypes.CDLL(f"{d}/w.so")
        lib.predict.argtypes, lib.update.argtypes, lib.update.restype, lib.floor_now.restype, lib.height.restype, lib.climb.restype = [F, F], [F, F, F, ctypes.c_uint], F, F, F, F
        for name, floor in floors.items():
            out[name] = []
            for s in seeds:
                lib.reset()
                rng, h, v, q = np.random.default_rng(s), 1.0, 0.0, []
                for i in range(int(8 * 400)):
                    t = i / 400
                    dv = (0.2 + rng.normal(0, 1.0)) / 400
                    v, h = v + dv, h + v / 400
                    lib.predict(dv, 1 / 400)
                    if i % 13 == 0:
                        got = lib.update(float(1.0 - floor(t) + rng.normal(0, 0.004)), h, v, int(t * 1e6) + 1000)
                        if got >= 0:
                            v, h = v + 6.0 * (got - h), h + 0.7 * (got - h)
                        else:
                            h, v = lib.height(), lib.climb()
                    q.append((h - 1.0, lib.floor_now() - floor(t)))
                q = np.array(q)
                out[name].append(dict(seed=s, height_error_m=round(float(np.abs(q[:, 0]).max()), 3), height_error_end_m=round(float(q[-1, 0]), 3), floor_error_end_m=round(float(q[-1, 1]), 3)))
        return out
    for name, floor in floors.items():
        out[name] = []
        for s in seeds:
            f, rng, q = GateFilter(config.load(overrides=[f"setup={B.LAPS}"])), np.random.default_rng(s), []
            p = np.array([-1.3, 0.0, f.hgate - 1.0])
            R = body_rot(0, 0, 0)
            uv, z = GC.project(f.P, p + R @ f.off, R @ camera_rot(-0.09, 0.0), f.cam)
            use = (z > 0.05) & (uv > 0).all(1) & (uv < [639, 479]).all(1)
            for i in range(400):
                t = 0.02 * i
                f.telemetry(t, rng.normal(0, 0.003, 3), rng.normal(0, 0.03, 3), 1.0, tof=float(1.0 - floor(t) + rng.normal(0, 0.004)))
                f.order(t, 0.0, 0.0, 0.0, lift=1.0)
                if i % 2 and t < 1.8:                                  # then without corners: with them the height is the camera's
                    f.frame(t - 0.02, uv + rng.normal(0, 1.5, (8, 2)), use)
                if f.ready and t > 1.8:
                    q.append((f.hgate - f.state(t).p[2] - 1.0, f.floor - floor(t)))
            q = np.array(q)
            out[name].append(dict(seed=s, height_error_m=round(float(np.abs(q[:, 0]).max()), 3), height_error_end_m=round(float(q[-1, 0]), 3), floor_error_end_m=round(float(q[-1, 1]), 3)))
    return out


def W09(layer, seeds):
    """The same way over a flat floor, over what the set-up says lies there, and over that 10 cm farther on than it says."""
    given = [tuple(b) for b in config.load(overrides=[f"setup={B.LAPS}"])["course"]["floor_boxes"]]
    moved = [(b[0] + 0.1, b[1] + 0.1, *b[2:]) for b in given]
    return {name: [flown(layer, B.LAPS, s, 2, bench_args=dict(boxes=q)) for s in seeds] for name, q in (("flat", []), ("as told", given), ("10 cm farther on", moved))}


def D06(layer, seeds):
    """Down behind the gate, where no corner is looked for, and no map either: how long it goes on by its reckoning alone."""
    from types import SimpleNamespace
    from stampfly_fpv.landing import LandPhase
    out = {}
    for look in (True, False):
        for falls in (True, False):
            s = SimpleNamespace(p=np.array([-0.8, 0.6, 0.0]), v=np.zeros(3), yaw=0.0, age=0.0)
            f, t = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=0)), 0.8, (-0.8, 0.6), 0.8, look=look), 0.0
            while True:
                s.age = t
                kind, why, _ = f.step(t, SimpleNamespace(tof_bottom_mm=0, state_name="FLYING", stick_inhibit=False))
                if kind == "end":
                    break
                s.p[2] += 0.006 * falls
                t += 0.02
            out[f"look={look}, the estimate {'comes down' if falls else 'stands still'}"] = [dict(why=why, orders_for_s=round(t, 2))]
    return out


def D11(layer, seeds):
    """On the way down the filter's place is put 0.30 m to the side at once."""
    out = {"none": [], "0.30 m": []}
    for s in seeds:
        for name, off in (("none", 0.0), ("0.30 m", 0.30)):
            b = B.Model(B.LAPS, s, at=(*LAND, 0.0), pitch=-20.0, yaw=np.arctan2(-LAND[1], -LAND[0]))
            f, at, rows = b.land_phase(LAND), [None], []

            def each(kind, o, b=b, f=f, at=at, rows=rows, off=off):
                if at[0] is None and b.world.hgate - b.truth()[0][2] < 0.5:
                    at[0] = b.now
                    b.f.x = b.f.x + np.eye(N)[1] * off
                    b.f.ahead = None
                rows.append((b.now, *f.sum, *(o[1:3] if kind == "sticks" else (np.nan, np.nan)), f.down is not None, b.truth()[0][1] - LAND[1]))
            why = b.fly(f, 25.0, each=each)
            q, i = np.array(rows, float), next(i for i, r in enumerate(rows) if at[0] is not None and r[0] >= at[0])
            again = next((r[0] - at[0] for r in rows[i + 2:] if r[6] and not all(x[6] for x in rows[i:i + 3])), None)
            out[name].append(dict(seed=s, why=why, ok=why == "down at home", sum_step=np.abs(q[i + 1, 1:4] - q[i, 1:4]).max().round(4), tilt_step_deg=round(float(np.abs(q[i + 1, 4:6] - q[i, 4:6]).max() * 30), 1),
                                  down_again_after_s=again and round(float(again), 2), side_way_m=round(float(np.abs(q[i:, 7]).max()), 3), seconds=round(b.now - q[0, 0], 1)))
    return out


def A03(layer, seeds):
    """Hardly any thrust and much torque at once: what the motors can give of it."""
    p = V.params_from_config(config.load()["vehicle"])
    back = np.linalg.inv(np.stack([np.asarray(V.mixer(p, *x)) for x in ((1.0, jnp.zeros(3)), *((0.0, jnp.eye(3)[i]) for i in range(3)))], 1))
    out = {}
    for tau in (0.0052, 0.0026, 0.0013):
        for v in (3.8,):
            top = float(V.duty_to_thrust(p, v))
            want = np.array([0.0672, tau, tau, 0.0])
            m = np.asarray(V.mixer_priority(p, want[0], jnp.array(want[1:]), v), float)
            each = max(min(want[0] / 4, top - max(m - m.mean())), 0.0)
            before = each + (m - m.mean())
            q = m - m.mean()
            say = lambda x: dict(motors_N=x.round(4).tolist(), after_the_limits=(back @ np.clip(x, 0, top)).round(5).tolist())      # noqa: E731
            out[f"roll and pitch {tau} Nm, {v} V"] = [dict(asked=want.tolist(), top_N=round(top, 4), can_be_done=bool(np.ptp(q) <= top), before=say(before), now=say(m))]
    return out


def A05(layer, seeds):
    """The same orders with a full, a half and an empty battery: 1 s of hover, then four tilts of 9 deg to either side."""
    out = {}
    for volts in (4.2, 3.8, 3.4):
        out[f"{volts} V"] = []
        for s in seeds:
            try:
                b = bench(layer, B.STANDARD, s, volts=volts)
            except (AssertionError, RuntimeError) as e:
                out[f"{volts} V"].append(dict(seed=s, hover_throttle=None, motors_at_their_limit_pct=None, sank_m=None, tilt_error_rms_deg=None, why=str(e)))
                continue
            hover, z0, sat, err = b.hover, b.truth()[0][2], [], []
            for i in range(200):
                want = 0.0 if i < 50 or i >= 170 else 0.3 * (-1) ** ((i - 50) // 30)
                b.step((hover, want, 0.0, 0.0))
                sat.append(float((np.asarray(b.duty) >= 0.949).any(axis=1).mean()) if layer == "J" else float(max(b.telem.motor) >= 1000))
                R = b.truth()[2]
                err.append(np.degrees(np.arctan2(R[2, 1], R[2, 2])) - 30 * np.sign(want) * max(abs(want) - 0.05, 0) / 0.95)
            out[f"{volts} V"].append(dict(seed=s, hover_throttle=round(hover, 3), motors_at_their_limit_pct=round(100 * float(np.mean(sat)), 1), sank_m=round(float(b.truth()[0][2] - z0), 3),
                                          tilt_error_rms_deg=round(float(np.sqrt(np.mean(np.square(err)))), 2), why=""))
            if layer == "S":
                b.close()
    return out


def A07(layer, seeds):
    """A top that is 1 mN too low for what roll or pitch ask for: which torque it costs."""
    import test_mixer_priority as T
    F = ctypes.c_float * 4
    out = {}
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "w.cpp").write_text(T.WRAP % T.HEADER)
        subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-o", f"{d}/w.so", f"{d}/w.cpp"], check=True)
        lib = ctypes.CDLL(f"{d}/w.so")
    lib.mix.argtypes = [ctypes.c_float, F, F, ctypes.c_float, F]
    for top in (0.16, 0.159, 0.14):
        o, rp = F(), np.array([0.0, -0.08, 0.0, 0.08])
        lib.mix(0.32, F(*rp), F(0, 0, 0, 0), top, o)
        m = np.array(o)
        real = np.clip(m, 0, top)
        axes = lambda x: dict(thrust=round(float(x.sum()), 4), roll=round(float(x @ [-1, -1, 1, 1]), 4), pitch=round(float(x @ [1, -1, -1, 1]), 4), yaw=round(float(x @ [1, -1, 1, -1]), 4))     # noqa: E731
        out[f"top {top} N"] = [dict(motors_N=m.round(4).tolist(), over_the_top_mN=round(1000 * float(max(m.max() - top, 0)), 2), asked=axes(0.08 + rp), after_the_limits=axes(real))]
    return out


def X04(layer, seeds):
    """The push of W02 and 0.8 s without pictures at once."""
    def blind(b, t0):
        since = [None]

        def lost(t):
            if since[0] is None and b.truth()[0][0] > -0.8:
                since[0] = t
            return since[0] is not None and t < since[0] + 0.8
        b.lost = lost
    out = {}
    for a in (0.5, -0.5) if layer == "J" else (0.0,):
        def both(b, t0, a=a):
            blind(b, t0)
            if a:
                wind(a, 0.4)(b, t0)
        for w in (None, 0.3):
            cases = (("neither", None), ("the push", wind(a, 0.4)), ("no pictures", blind), ("both", both)) if layer == "J" else (("neither", None), ("no pictures", blind))
            for name, f in cases:
                out[f"{name}, {a:+.1f} m/s2, wait {w}"] = [flown(layer, B.STANDARD, s, fault=f, wait=w, look=speed) for s in seeds]
    return out


def X06(layer, seeds):
    """On the second of three laps the velocity goes wrong as in W04 and the corners are 8 px off as in V06."""
    def put(vel, px):
        def fault(b, t0):
            since = [None]

            def start():
                if since[0] is None and b.passes:
                    since[0] = b.passes[0][0]
                return since[0]
            drift(b, 0.2 * vel, start)
            left = [15]

            def bad(t, uv, use):
                if px and len(b.passes) == 1 and left[0] > 0 and -0.8 < b.truth()[0][0] < 0 and b.truth()[1][0] > 0:
                    left[0] -= 1
                    return uv + [8.0, 0.0], use
                return uv, use
            b.bad = bad
        return fault
    return {name: [flown(layer, B.LAPS, s, 3, put(v, p)) for s in seeds] for name, v, p in (("none", 0, 0), ("velocity", 1, 0), ("corners", 0, 1), ("both", 1, 1))}


CASES = {"M06": "J", "M09": "U", "V06": "JS", "V07": "J", "V10": "JS", "W02": "J", "W03": "J", "W04": "J", "W05": "CJ", "W09": "JS", "D06": "U", "D11": "J", "A03": "J", "A05": "JS", "A07": "C",
         "X04": "JS", "X06": "J"}


def short(rows):
    """One line for a condition."""
    if not rows:
        return "-"
    if "margin_mm" in rows[0] or any("passes" in r for r in rows):
        m = [r["margin_mm"] for r in rows if r.get("margin_mm") is not None]
        n = lambda k: [r[k] for r in rows if r.get(k) is not None]                                                  # noqa: E731
        return (f"{sum(r['ok'] for r in rows)}/{len(rows)} ok, touched {sum(bool(r.get('touched')) for r in rows)}, least room {min(m) if m else None} mm (median {np.median(m) if m else None}), "
                f"passes true/counted {sorted({(r['passes'], r.get('counted')) for r in rows})}, side error {np.median(n('worst_side_error_m') or [np.nan]):.3f} m (most {max(n('worst_side_error_m') or [np.nan]):.3f}), "
                f"height error {np.median(n('worst_height_error_m') or [np.nan]):.3f}, waited {np.median(n('waited_s') or [0]):.2f} s, side way {max(n('side_way_m') or [0]):.3f}")
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed"]
    if len(rows) == 1:
        return json.dumps(rows[0], default=float)
    return ", ".join(f"{k} {np.nanmedian([r[k] if r[k] is not None else np.nan for r in rows]):.3f} [{np.nanmin([r[k] if r[k] is not None else np.nan for r in rows]):.3f}..{np.nanmax([r[k] if r[k] is not None else np.nan for r in rows]):.3f}]" for k in keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=sorted(CASES))
    ap.add_argument("--layers", default="UCJS")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rev = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    for case in a.only:
        for layer in CASES[case]:
            if layer not in a.layers:
                continue
            r = globals()[case](layer, range(a.seeds))
            json.dump(dict(case=case, layer=layer, version=rev, policy="state_orbit21a, mirrored", what=globals()[case].__doc__, flights=r), open(out / f"{case}-{layer}.json", "w"), indent=1, default=float)
            print(f"== {case} {layer}: {globals()[case].__doc__}")
            for k, rows in r.items():
                print(f"   {k}: {short(rows)}", flush=True)


if __name__ == "__main__":
    main()
