"""Closed loop on SILS: the student flies the unmodified vehicle firmware (with this repository's vehicle app) through
a gate, over the real link frames.

Per episode (fixed seeds, single gate, the same courses as evaluate.py's 1gate_nominal):
  1. SILS boots, takes off with the TAKEOFF action and climbs to the episode's start height with VEL frames.
  2. The course is laid so that its start pose is the vehicle's pose at that moment.
  3. Every 20 ms: the frames the XIAO would have delivered by now are rendered from the SILS truth pose (VGA,
     exposure blur, JPEG q75, area downsample: render.true_pipeline) with the camera timing of configs/default.yaml
     (41 fps, 27 ms latency with jitter, drops); deploy.StudentPilot turns them into sticks; a STICK frame goes to the
     vehicle app `--control-delay` later.
  4. The outcome is judged with the environment's rules on the SILS truth (gate plane crossing, collision sphere
     against the gate frame and the room, flip, timeout). SILS itself has no gate and no walls.
  5. On success a HOVER action follows; the vehicle is watched until it is slower than 0.2 m/s (6 s at most) and
     the farthest point it reached behind the gate plane is recorded: the room a real flight needs behind the gate.

  python scripts/sils_closed_loop.py --episodes 16 --out results/sils_closed_loop
  python scripts/sils_closed_loop.py --episodes 16 --thrust-eff 0.86 --tag heavy   # a weaker (heavier) vehicle

Simulation only: nothing here talks to hardware.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from stampfly_fpv import config, course as C, render as Rn, vehicle as V  # noqa: E402
from stampfly_fpv.deploy import SPEED_LIMIT, StudentPilot, pitch_floor  # noqa: E402
from stampfly_fpv.env import Env, OUTCOMES  # noqa: E402
from stampfly_fpv.sils_link import SilsVehicle, proto  # noqa: E402
from stampfly_fpv.viz import EXPOSURE_SUBFRAMES, FrameRenderer  # noqa: E402

FULL_THRUST_N = 0.672      # throttle 1.0 in STABILIZE (pid_controller.cpp), as in vehicle.py
SUB_MS = 5                 # SILS truth is sampled every 5 ms for the camera poses


def yaw_of(q):
    return float(np.asarray(V.quat_to_euler(jnp.asarray(q)))[2])


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def qmul(a, b):
    return np.asarray(V.quat_mul(jnp.asarray(a), jnp.asarray(b)))


class Frame2Course:
    """SILS world -> course frame: the vehicle's pose at the handover becomes the course's start pose (x, y, yaw).
    Heights are kept (both floors are z = 0)."""

    def __init__(self, sils_pos, sils_yaw, start_pos, start_yaw):
        self.d = start_yaw - sils_yaw
        c, s = np.cos(self.d), np.sin(self.d)
        self.R = np.array([[c, -s], [s, c]])
        self.p0, self.s0 = np.asarray(sils_pos[:2]), np.asarray(start_pos[:2])

    def pos(self, p):
        return np.concatenate([self.R @ (np.asarray(p[:2]) - self.p0) + self.s0, p[2:3]])

    def vel(self, v):
        return np.concatenate([self.R @ np.asarray(v[:2]), v[2:3]])

    def quat(self, q):
        return qmul(qz(self.d), q)


def interp_pose(hist, t):
    """Pose at time t from the (t, pos, quat) samples, linear in position, normalised lerp in attitude."""
    ts = np.array([h[0] for h in hist])
    i = int(np.clip(np.searchsorted(ts, t), 1, len(hist) - 1))
    (t0, p0, q0), (t1, p1, q1) = hist[i - 1], hist[i]
    f = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0.0, 1.0))
    q1 = q1 if np.dot(q0, q1) >= 0 else -q1
    q = (1 - f) * q0 + f * q1
    return (1 - f) * p0 + f * p1, q / np.linalg.norm(q)


def run_episode(env, fr, pilot, key, args, log_path):
    kd, kc, ks = jax.random.split(key, 3)
    dom = env.nominal_domain()
    crs = C.sample(kc, env.cc, False, env.rc)
    rng = np.random.default_rng(int(np.asarray(jax.random.randint(ks, (), 0, 2**31 - 1))))
    start_pos, start_yaw = np.asarray(crs.start_pos), float(crs.start_yaw)
    cam = env.cfg["timing"]
    fps, lat0, jit, drop, expo = cam["camera_fps"], cam["camera_latency"], cam["camera_latency_jitter"], \
        cam["frame_drop"], cam["exposure"]
    sils_env = {}
    if args.thrust_eff is not None:
        sils_env["SILS_EMU_THRUST_EFF"] = str(args.thrust_eff)
    rec = dict(outcome="no_takeoff", gate_err=None, pass_time=None, traj=[], sticks=[])
    with SilsVehicle(env=sils_env, noise=args.noise, seed=args.sils_seed, log=log_path) as v:
        if not v.takeoff(settle=1.0):
            return rec, crs
        # climb to the start height with VEL frames (P on the true height, as a host mission would on telemetry)
        target = -start_pos[2]
        for _ in range(400):
            err = target - (-v.truth["pos"][2])
            if abs(err) < 0.03 and abs(v.truth["vel"][2]) < 0.05:
                break
            v.step([proto.vel(v.seq(), 0, 0, float(np.clip(1.5 * err, -0.3, 0.3)), 0)], 20)
        v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20)
        v.idle(1.5)
        tr = v.truth
        f2c = Frame2Course(tr["pos"], yaw_of(tr["quat"]), start_pos, start_yaw)
        hover_thr = float(v.telem.thrust_n) / FULL_THRUST_N
        pilot.reset(hover_thr)
        t0 = tr["t"]
        hist = [(0.0, f2c.pos(tr["pos"]), f2c.quat(tr["quat"]))]
        phase = float(rng.uniform(0, 1 / fps))
        next_k, pending = 0, []          # frames captured but not yet arrived: (arrival, capture)
        delay_sub = int(round(args.control_delay * 1000 / SUB_MS))
        n_sub = 20 // SUB_MS
        p_prev = hist[0][1]
        outcome, gate_err, pass_time = 0, None, None
        max_steps = env.max_steps
        rec.update(hover_thr=hover_thr, start_height=float(-tr["pos"][2]), vbat=tr["vbat"])
        for step in range(max_steps):
            now = hist[-1][0]
            # camera: frames captured up to now, each arriving a latency later (or never)
            while phase + next_k / fps <= now:
                cap = phase + next_k / fps
                if rng.uniform() >= drop:
                    pending.append((cap + lat0 + jit * abs(rng.standard_normal()), cap))
                next_k += 1
            arrived = sorted([c for a, c in pending if a <= now])
            pending = [(a, c) for a, c in pending if a > now]
            if arrived:                   # the receiver hands the policy the newest complete frame only
                cap = arrived[-1]
                ts = np.linspace(cap - expo, cap, EXPOSURE_SUBFRAMES)
                ps, qs = zip(*[interp_pose(hist, t) for t in ts])
                subs = np.asarray(fr._vga(jnp.asarray(np.stack(ps), jnp.float32), jnp.asarray(np.stack(qs), jnp.float32),
                                          dom, crs))
                small, _, _ = Rn.true_pipeline(subs, float(dom.brightness), float(dom.contrast), float(dom.noise_std),
                                               pilot.size, fr.quality, rng)
                pilot.on_frame(small, cap)
            floor = None
            if args.speed_limit:           # the same governor as fly_policy.py, on the vehicle's own estimate
                floor = pitch_floor(float(np.hypot(v.telem.vel[0], v.telem.vel[1])), *args.speed_limit)
            sticks = pilot.act(now, pitch_floor=floor)
            frame = proto.stick(v.seq(), *[float(x) for x in sticks])
            for i in range(n_sub):
                tr = v.step([frame] if i == delay_sub else [], SUB_MS)
                hist.append((tr["t"] - t0, f2c.pos(tr["pos"]), f2c.quat(tr["quat"])))
            hist = hist[-200:]
            p1 = hist[-1][1]
            rec["traj"].append([hist[-1][0]] + p1.tolist() + hist[-1][2].tolist())
            rec["sticks"].append(sticks.tolist())
            # what the vehicle's guard sees (its own estimate) next to the truth
            tm = v.telem
            es, ea = float(np.hypot(tm.vel[0], tm.vel[1])), float(-tm.pos[2])
            ts_ = float(np.hypot(v.truth["vel"][0], v.truth["vel"][1]))
            g = rec.setdefault("guard", dict(est_speed_max=0.0, true_speed_max=0.0, est_alt_min=ea, est_alt_max=ea))
            g.update(est_speed_max=max(g["est_speed_max"], es), true_speed_max=max(g["true_speed_max"], ts_),
                     est_alt_min=min(g["est_alt_min"], ea), est_alt_max=max(g["est_alt_max"], ea))
            if tm.stick_inhibit and "at" not in g:
                g["at"] = dict(t=hist[-1][0], est_speed=es, true_speed=ts_, est_alt=ea, true_alt=float(-v.truth["pos"][2]))
            # judgement, as Env.step
            Rg = np.asarray(C.gate_rot(crs.yaw[0]))
            a, b = Rg.T @ (p_prev - np.asarray(crs.pos[0])), Rg.T @ (p1 - np.asarray(crs.pos[0]))
            crossed_fwd, crossed_back = a[0] < 0 <= b[0], a[0] >= 0 > b[0]
            f = float(np.clip(-a[0] / max(b[0] - a[0], 1e-6), 0, 1))
            pc = a + f * (b - a)
            inside = abs(pc[1]) < env.half and abs(pc[2]) < env.half
            e = np.asarray(V.quat_to_euler(jnp.asarray(hist[-1][2])))
            if crossed_fwd and inside:
                outcome, gate_err, pass_time = 1, float(np.hypot(pc[1], pc[2])), hist[-1][0]
            elif bool(env._collides(jnp.asarray(p1, jnp.float32), crs)) or v.truth["state"] != "FLYING":
                outcome = 2
            elif (crossed_fwd and not inside and abs(pc[1]) < 1.5 and abs(pc[2]) < 1.5) or (crossed_back and inside):
                outcome = 3
            elif abs(e[0]) > 1.4 or abs(e[1]) > 1.4:
                outcome = 4
            elif hist[-1][0] >= env.cc["episode_time"] - 1e-6:
                outcome = 5
            p_prev = p1
            if outcome:
                break
        rec.update(outcome=OUTCOMES[outcome], gate_err=gate_err, pass_time=pass_time, flags=int(v.telem.flags),
                   guard_tripped=bool(v.telem.stick_inhibit),
                   mode_at_end=v.truth["mode"])
        if outcome == 1:                  # hand back: how far does the vehicle go before position hold stops it?
            Rg = np.asarray(C.gate_rot(crs.yaw[0]))
            gp = np.asarray(crs.pos[0])
            rec["pass_speed"] = float(np.linalg.norm(v.truth["vel"]))
            v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20)
            alts, t_stop, beyond = [], None, 0.0
            for k in range(60):
                v.idle(0.1)
                alts.append(float(-v.truth["pos"][2]))
                pc = f2c.pos(v.truth["pos"])
                beyond = max(beyond, float((Rg.T @ (pc - gp))[0]))
                rec["traj"].append([v.truth["t"] - t0] + pc.tolist() + f2c.quat(v.truth["quat"]).tolist())
                if float(np.linalg.norm(v.truth["vel"])) < 0.2:
                    t_stop = 0.1 * (k + 1)
                    break
            rec.update(after_hover=dict(state=v.truth["state"], mode=v.truth["mode"], alt_min=min(alts),
                                        alt_max=max(alts), stop_time=t_stop, beyond_gate=beyond))
    return rec, crs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="checkpoints/student_slow/student.pkl")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=101)          # evaluate.py CONDITIONS["1gate_nominal"]
    ap.add_argument("--control-delay", type=float, default=0.010, help="[s] stick frame age at the vehicle (0..0.015)")
    ap.add_argument("--thrust-eff", type=float, default=None, help="SILS_EMU_THRUST_EFF (lower = a heavier vehicle)")
    ap.add_argument("--noise", default="off", choices=["off", "n0", "n1", "n2"],
                    help="SILS sensor noise level (n2: IMU noise and bias, vibration, ToF and baro noise)")
    ap.add_argument("--sils-seed", type=int, default=1)
    ap.add_argument("--tag", default="nominal")
    ap.add_argument("--speed-limit", type=float, nargs=3, metavar=("SOFT", "HARD", "BRAKE"), default=list(SPEED_LIMIT),
                    help="limit the forward stick by the vehicle's estimated speed (deploy.pitch_floor)")
    ap.add_argument("--no-speed-limit", dest="speed_limit", action="store_const", const=None)
    ap.add_argument("--out", default="results/sils_closed_loop")
    ap.add_argument("--override", action="append", default=[],
                    help="config override key.sub=value (repeatable), e.g. setup=cardboard_table")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = Env(config.load(overrides=["course.num_gates=1"] + args.override), randomize=False)
    fr = FrameRenderer(env)
    pilot = StudentPilot(args.student, env.cfg)
    res = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, key in enumerate(jax.random.split(jax.random.PRNGKey(args.seed), args.episodes)):
        rec, crs = run_episode(env, fr, pilot, key, args, str(out / f"{args.tag}_ep{i:02d}.console.log"))
        tj = np.array(rec.pop("traj")) if rec["traj"] else np.zeros((0, 8))
        st = np.array(rec.pop("sticks")) if rec["sticks"] else np.zeros((0, 4))
        np.savez_compressed(out / f"{args.tag}_ep{i:02d}.npz", traj=tj, sticks=st, gate_pos=np.asarray(crs.pos[0]),
                            gate_yaw=float(crs.yaw[0]))
        (out / f"{args.tag}_ep{i:02d}.console.log").unlink(missing_ok=True)
        rec["episode"] = i
        res.append(rec)
        print(json.dumps(rec), flush=True)
        if len(tj):
            Rg = np.asarray(C.gate_rot(crs.yaw[0]))
            g = (Rg.T @ (tj[:, 1:4] - np.asarray(crs.pos[0])).T).T       # gate frame: u along the normal, v right, w down
            col = {"success": "tab:green", "collision": "tab:red", "missed_gate": "tab:orange"}.get(rec["outcome"], "gray")
            ax[0].plot(g[:, 0], g[:, 1], color=col, lw=1)
            ax[1].plot(g[:, 0], -g[:, 2], color=col, lw=1)
    h = env.half
    for a, lab in zip(ax, ("right of the gate centre [m]", "above the gate centre [m]")):
        a.plot([0, 0], [-h, h], color="k", lw=3)
        a.set_xlabel("along the gate normal [m]")
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
    n = len(res)
    ok = [r for r in res if r["outcome"] == "success"]
    summary = dict(tag=args.tag, episodes=n, success=len(ok), outcomes={o: sum(r["outcome"] == o for r in res) for o in
                   sorted({r["outcome"] for r in res})},
                   gate_err_mean=float(np.mean([r["gate_err"] for r in ok])) if ok else None,
                   pass_time_mean=float(np.mean([r["pass_time"] for r in ok])) if ok else None,
                   held_after_gate=sum(r.get("after_hover", {}).get("state") == "FLYING" for r in ok),
                   guard_tripped=sum(bool(r.get("guard_tripped")) for r in res),
                   pass_speed_mean=float(np.mean([r["pass_speed"] for r in ok])) if ok else None,
                   pass_speed_max=float(np.max([r["pass_speed"] for r in ok])) if ok else None,
                   beyond_gate_max=float(np.max([r["after_hover"]["beyond_gate"] for r in ok])) if ok else None,
                   stopped=sum(r["after_hover"]["stop_time"] is not None for r in ok),
                   args=vars(args))
    fig.suptitle(f"SILS closed loop ({args.tag}): {len(ok)}/{n} through the gate (green), SILS truth in the gate frame")
    fig.tight_layout()
    fig.savefig(out / f"{args.tag}.png", dpi=110)
    (out / f"{args.tag}.json").write_text(json.dumps(dict(summary=summary, episodes=res), indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
