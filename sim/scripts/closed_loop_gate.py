"""The whole chain in the simulator before it flies: rendered camera frames -> corner network -> gate filter -> state
policy -> sticks -> vehicle, with the code of the flight tool (gate_tracker, runner.GatePhase, deploy.StatePilot).

What the training only imitates with random errors is real here: the errors come from the images and the filter. The
vehicle's telemetry is imitated: attitude with its bias, optical-flow velocity with a wrong scale, and a height that goes
wrong over the table under the gate, where the ToF sees the table. Every episode is another random vehicle, start,
camera mounting and light.

  python scripts/closed_loop_gate.py --policy checkpoints/<policy>/teacher.pkl --corners checkpoints/<corners>/corners.pkl \\
         --episodes 30 --override setup=cardboard_table_short_measured
"""
import argparse
import copy
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv import config, course as C, render as Rn, vehicle as V  # noqa: E402
from stampfly_fpv.deploy import StatePilot  # noqa: E402
from stampfly_fpv.env import Env  # noqa: E402
from stampfly_fpv.gate_filter import State  # noqa: E402
from stampfly_fpv.gate_tracker import IMAGE, GateTracker, corner_finder  # noqa: E402
from stampfly_fpv.landing import LandPhase  # noqa: E402
from stampfly_fpv.room import Room  # noqa: E402
from stampfly_fpv.runner import GatePhase, LeavePhase, Limits, RoundPhase, gate_ready  # noqa: E402


class Frames:
    def __init__(self):
        self.new, self.received = None, 0

    def take(self):
        f, self.new = self.new, None
        return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--corners", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--hand-over", type=float, default=0.3)
    ap.add_argument("--laps", type=int, default=1, help="passes in a row, with setup=loop_one_gate and its policy")
    ap.add_argument("--every", type=int, default=1, help="look at every n-th frame only (a slow computer)")
    ap.add_argument("--extra-latency", type=float, default=0.0, help="[s] more from frame to position (a slow computer)")
    ap.add_argument("--nominal", action="store_true")
    ap.add_argument("--hover-error", type=float, default=0.0, help="the measured hover throttle is wrong by this")
    ap.add_argument("--height-gains", type=float, nargs=2, metavar=("KZ", "KVZ"), help="deploy.StatePilot's height_gains")
    ap.add_argument("--no-brake-below", type=float, default=1.1, help="[m/s] GatePhase no_brake_below")
    ap.add_argument("--no-brake-ban", action="store_true", help="let the policy brake in the opening (GatePhase no_brake=None)")
    ap.add_argument("--kick", type=float, nargs=2, metavar=("U", "DOWN"), help="[m] [m/s] [rad] U before the gate it is suddenly this much faster downwards")
    ap.add_argument("--floor-step", type=float, nargs=2, metavar=("LOW", "HIGH"),
                    help="[m] something flat of this height lies on the floor somewhere on the way (a treadmill, a mattress), "
                         "0.7 m by 1.4 m: the downward sensor measures its top. Its place and height differ per episode")
    ap.add_argument("--floor-step-ahead", action="store_true", help="with --floor-step: always across the way in front of the gate")
    ap.add_argument("--bed", type=float, nargs=3, metavar=("SIDE", "HEIGHT", "EDGE"),
                    help="[m] a bed all along the right (SIDE > 0) or left of the gate from |SIDE| on, HEIGHT high, its EDGE sloping over this width")
    ap.add_argument("--box", type=float, nargs=5, action="append", default=[], metavar=("FRONT", "BACK", "LEFT", "RIGHT", "HEIGHT"),
                    help="[m] something flat lies here, in the gate's frame (a treadmill under the gate): -0.6 0.6 -0.4 0.3 0.13. "
                         "May be given again: its motor hood is -0.62 -0.2 -0.4 0.3 0.28")
    ap.add_argument("--limits", type=float, nargs=4, metavar=("FRONT", "BACK", "LEFT", "RIGHT"), help="[m] end the flight where the flight tool would "
                    "land it: --keep of fly_policy.py, and its checks for too low and too high")
    ap.add_argument("--min-alt", type=float, default=0.25, help="[m] with --limits: too low, by the range sensor. Over a bed 0.65 m high it needs 0.15")
    ap.add_argument("--late", type=float, nargs=2, metavar=("EVERY", "DELAY"), help="[s] [s] now and then (EVERY on average) the telemetry comes up to DELAY "
                    "late for 0.5 to 1.5 s, as on a busy channel. Real, 2026-12-28 21:03: about 5 0.38")
    ap.add_argument("--late-unknown", action="store_true", help="with --late: the ground takes late telemetry for new, as it did in that flight")
    ap.add_argument("--room", help="a room measured from photos (stampfly_fpv/room.py): what the downward sensor sees besides the gate's stand, and what "
                    "ends a flight as a collision. Instead of --box and --bed; give the free space with --override course.keep=[...]")
    ap.add_argument("--room-reads", choices=("nearest", "most"), default="nearest", help="with --room: the range is that of the nearest surface in the "
                    "sensor's cone, or of the one that fills most of it")
    ap.add_argument("--stray", type=float, nargs=3, metavar=("FRONT", "BACK", "RANGE"),
                    help="[m] between these distances behind the gate (in front: negative) the downward sensor reads RANGE, whatever is below: 0.2 0.45 0.045")
    ap.add_argument("--ahead", type=float, nargs=2, metavar=("DU", "DV"), help="[m] 0.20 m before the gate, where no corner is "
                    "in view any more, the filter gets this much ahead of the vehicle and to the right of it (real, 2026-12-28: 0.15 -0.09, and 0.25 0)")
    ap.add_argument("--round", action="store_true", help="with --laps: the passes by a policy for one pass, the way back by a formula (RoundPhase)")
    ap.add_argument("--leave", type=float, default=0.12, help="[m] with --round: so far on behind the gate before it brakes and turns")
    ap.add_argument("--turn", type=float, nargs=2, metavar=("RADIUS", "SPEED"), help="[m] [m/s] with --round: behind the gate half a circle without stopping, "
                    "from where --hand-over says, instead of --leave and the first two corners of --way")
    ap.add_argument("--way", type=float, nargs=5, default=[0.35, 0.90, 1.05, 1.0, 1.0], metavar=("BEHIND", "BESIDE", "FRONT", "SPEED", "GLANCE"), help="[m] [m/s] [rad] BackPhase, with --round")
    ap.add_argument("--no-lane", action="store_true", help="leave the roll in the opening to the policy (GatePhase lane=None)")
    ap.add_argument("--steady-height", type=float, metavar="SD", help="[m] the vehicle tells a floor that changes its height from a movement of "
                    "its own (firmware/app/floor_step.hpp), with this error of its height over the new floor. Default: the firmware before")
    ap.add_argument("--flow-drift", type=float, default=0.0, help="[m/s] std of a slow error (3 s) of the vehicle's horizontal velocity. 0.10 gives 0.5 m (std) "
                    "in 8 s without the gate; the one real flight that shows it was off by 0.7 m (2026-12-27 18:52)")
    ap.add_argument("--truth", nargs="*", choices=("p", "v", "climb", "height"), help="the policy is told (all of it, or only its position, velocity, climb rate or height) where the vehicle truly is, without error and delay: is it what it "
                    "does, or what it knows?")
    ap.add_argument("--log-camera", action="store_true", help="with --out: also NNN_camera.csv, where the camera truly was (t, position in the "
                    "gate frame [m], its rotation there, row by row), every 0.02 s: to draw the room as seen from there")
    ap.add_argument("--land", type=float, nargs=2, metavar=("U", "V"), help="[m] with --laps: after the last pass down to the floor at this place "
                    "beside the gate (stampfly_fpv/landing.py); a flight only counts when it is down there")
    ap.add_argument("--beside", type=float, help="[m] with --land: the policy flies its turn on until it is so far beside the gate's middle")
    ap.add_argument("--land-seen", action="store_true", help="with --land: the policy flies on until it sees the gate again, and the vehicle looks at it on the way down")
    ap.add_argument("--drain", type=float, default=0.0, help="[V/s] the battery's open-circuit voltage falls by this")
    ap.add_argument("--flow-jumps", type=float, default=0.0, help="[m/s] std of an error of the vehicle's horizontal velocity that lasts 0.06 s. "
                    "0.15 is what a real flight showed against its path by camera and room map (2026-12-29 09:21; off by 0.14, 0.08, 0.05 m/s "
                    "over 0.1, 0.3, 1 s)")
    ap.add_argument("--map-offset", type=float, default=0.0, help="[m] with --map-fix: the gate stands this far (std per axis, another "
                    "offset every episode) from where the map has it: it was moved after the map was made, or measured wrongly in it")
    ap.add_argument("--map-fix", type=float, nargs=4, metavar=("RATE", "LATE", "SD", "MISS"), help="[1/s] [s] [m] [share] the camera's position from "
                    "pictures matched against a map of the room, as measured on recordings: so often, so late, so wrong, and failing in this share "
                    "of 0.3 s stretches. Not drawn and matched here: the true position with those errors")
    ap.add_argument("--mirror", action="store_true", help="fly the policy left for right (with course.loop_side the other way)")
    ap.add_argument("--back-lift", type=float, default=0.0, help="[m] a loop's way back is this much higher")
    ap.add_argument("--out", help="directory for one .csv per episode and summary.json")
    ap.add_argument("--frames-dir", help="write what the policy flies on here: every second camera image, the corners found marked")
    ap.add_argument("--override", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.override + ([f"course.laps={a.laps + bool(a.turn) + 2 * bool(a.land)}"] if a.laps > 1 else []))
    env = Env(cfg, randomize=not a.nominal)
    if env.guide != bool(pickle.load(open(a.policy, "rb")).get("guide")):
        raise SystemExit("the policy and --override action.guide=... do not belong together")
    cam, table = cfg["camera"], cfg["course"].get("table")
    xy = Rn.pixel_rays(cam, 640, 480)
    draw = jax.jit(lambda p, q, d, c: Rn.render_rays(xy, p, q, d, c, env.boxes, env.room, images=env.wall_images,
                                                     bg=env.background)[0].reshape(480, 640, 3))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    find = corner_finder(a.corners, cam)
    rng = np.random.default_rng(a.seed)
    results = []
    room = Room.load(a.room) if a.room else None
    for ep in range(a.episodes):
        s = reset(jax.random.PRNGKey(1000 * a.seed + ep))
        dom, crs = s.domain, s.course
        Rg, gp = np.asarray(C.gate_rot(crs.yaw[0])), np.asarray(crs.pos[0])
        now, fr = [0.0], Frames()
        mine = cfg
        if crs.stand is not None:             # the flight tool is told the measured sizes of the stand
            rnd, front, back, side, height = (float(x) for x in crs.stand[:5])
            mine = copy.deepcopy(cfg)
            mine["course"]["table"].update(shape="round" if rnd > 0.5 else "square", front=front, back=back, side=side, height=height)
        tr = GateTracker(mine, find, fr, clock=lambda: now[0])
        last_u, queue, burst, late_rng = [None], [], [0.0, 0.0], np.random.default_rng([a.seed, ep, 7])
        given = [None]
        drift, jumps, jump_rng = np.zeros(2), np.zeros(2), np.random.default_rng([a.seed, ep, 13])
        level, wrong = [0.0, 0.0], [0.0]     # with --steady-height: the floor it knows and its error over it, now
        pilot = StatePilot(a.policy, tr.filter.hgate, int(cfg["action"]["history"]), height_gains=a.height_gains, mirror=a.mirror)
        over_bed = []
        scale, yaw0 = rng.uniform(0.6, 1.1), float(crs.start_yaw) + rng.normal(0, 0.05)
        lat, seen_h = float(dom.cam_latency), [None]
        step_rng = np.random.default_rng([a.seed, ep])       # apart from rng: the same flights with and without a step
        lump = None
        if a.floor_step:
            size = np.array([0.7, 1.4])[:: 1 if step_rng.random() < 0.5 else -1] / 2
            lump = step_rng.uniform([-0.9, -0.5], [0.7, 0.5]), size, step_rng.uniform(*a.floor_step)
            if a.floor_step_ahead:
                lump = np.array([-0.55, step_rng.uniform(-0.3, 0.3)]), np.array([0.2, 0.7]), lump[2]
        poses, k, phase, rows, why = [], 0, None, [], "not ready"
        views, landed, laps_done = [], None, None
        fixes, fix_rng = [0], np.random.default_rng([a.seed, ep, 12])
        map_off = fix_rng.normal(0, a.map_offset, 3) if a.map_offset else np.zeros(3)
        sticks = np.array([float(env.neutral(dom)), 0.0, 0.0, 0.0])

        def look_and_listen():
            """Telemetry of now, and the camera frames that have arrived by now."""
            nonlocal k
            p, q = np.asarray(s.body.pos), np.asarray(s.body.quat)
            poses.append((now[0], p, q))
            if a.log_camera:
                Rb, Rc = np.asarray(V.quat_to_rot(s.body.quat)), np.asarray(env.cam_rot_body(dom))
                views.append([now[0], *(Rg.T @ (p + Rb @ np.asarray(cfg["vehicle"]["camera"]["position"]) - gp)), *(Rg.T @ Rb @ Rc).ravel()])
            if a.map_fix:
                rate, late, sd, miss = a.map_fix
                while (fixes[0] + 1) / rate <= now[0]:
                    fixes[0] += 1
                    if np.random.default_rng([a.seed, ep, 11, int(fixes[0] / rate / 0.3)]).random() >= miss:
                        cam = p + np.asarray(V.quat_to_rot(s.body.quat)) @ np.asarray(cfg["vehicle"]["camera"]["position"])
                        fixes.append((now[0] + late, now[0], Rg.T @ (cam - gp) + map_off + fix_rng.normal(0, sd, 3)))
                while len(fixes) > 1 and fixes[1][0] <= now[0]:
                    _, t_fix, where = fixes.pop(1)
                    tr.filter.position(t_fix, where)
            e = np.asarray(V.quat_to_euler(s.body.quat))
            c_, s_ = np.cos(yaw0), np.sin(yaw0)
            v = np.asarray(s.body.vel)
            vt = np.array([(c_ * v[0] + s_ * v[1]) * scale, (-s_ * v[0] + c_ * v[1]) * scale, v[2]]) + rng.normal(0, 0.03, 3)
            if a.flow_jumps:
                jumps[:] = jumps * np.exp(-0.02 / 0.06) + a.flow_jumps * np.sqrt(1 - np.exp(-0.04 / 0.06)) * jump_rng.normal(0, 1, 2)
                vt[:2] += jumps
            if a.flow_drift:
                drift[:] = drift * np.exp(-0.02 / 3) + a.flow_drift * np.sqrt(1 - np.exp(-0.04 / 3)) * step_rng.normal(0, 1, 2)
                vt[:2] += drift
            r = Rg.T @ (p - gp)
            if a.ahead and last_u[0] is not None and last_u[0] <= -0.20 < r[0] and abs(r[1]) < 0.35 and tr.filter.ready:
                tr.filter.x[:2] += a.ahead                       # its position only: its velocity was right in the flight this comes from
            last_u[0] = r[0]
            under = 0.0
            if crs.stand is not None:
                on = np.hypot(r[0], r[1]) < front if rnd > 0.5 else -front < r[0] < back and abs(r[1]) < side
                under = height if on else 0.0
            elif table and np.abs(r[:2]).max() < table["top"] / 2:
                under = table["height"]
            if lump and not under and (np.abs(r[:2] - lump[0]) < lump[1]).all():
                under = lump[2]
            for b in a.box:
                if b[0] < r[0] < b[1] and b[2] < r[1] < b[3]:
                    under = max(under, b[4])
            if a.bed:
                sheet = a.bed[1] * float(np.clip((np.sign(a.bed[0]) * r[1] - abs(a.bed[0])) / max(a.bed[2], 1e-3), 0, 1))
                if sheet > under:
                    under = sheet
                    over_bed.append(-p[2] - sheet)
            seen = None
            if room:                     # the room's surface in its cone and the gate's stand
                at = np.array([r[0], r[1], -p[2]])
                seen = room.range_down(at, e[0], e[1], e[2] - float(crs.yaw[0]), reads=a.room_reads)
                if under > 0:
                    seen = min(seen, (-p[2] - under) / (np.cos(e[0]) * np.cos(e[1])))
                under = -p[2] - seen * np.cos(e[0]) * np.cos(e[1])
            h = -p[2] - under
            stray = a.stray and a.stray[0] < r[0] < a.stray[1] and abs(r[1]) < 0.3
            was = seen_h[0]
            seen_h[0] = h if was is None else was + 0.1 * (h - was)       # its estimator follows in 0.2 s
            if lump and was is not None and abs(h - was) > 0.05:           # and takes the step for a climb or a descent of its own
                vt[2] = -(seen_h[0] - was) / 0.02
            if a.steady_height is not None:
                if abs(under - level[0]) > 0.1:
                    level[:] = under, 0.0 if under < 0.1 else step_rng.normal(0, a.steady_height)
                wrong[0] += 0.1 * (level[1] - wrong[0])
                seen_h[0], vt[2] = -p[2] + wrong[0], v[2] - 0.1 * (level[1] - wrong[0]) / 0.02 + rng.normal(0, 0.03)
            m = SimpleNamespace(state_name="FLYING", stick_inhibit=False, vel=vt, pos=[(c_ * p[0] + s_ * p[1]) * scale, (-s_ * p[0] + c_ * p[1]) * scale, -seen_h[0]], tof_bottom_mm=1000 * a.stray[2] if stray else 1000 * h / (np.cos(e[0]) * np.cos(e[1])),
                                att=[e[0] + float(dom.vp.att_bias[0]), e[1] + float(dom.vp.att_bias[1]), e[2] - yaw0],
                                gyro=np.asarray(s.body.omega) + rng.normal(0, 0.02, 3))
            if a.late:                                                # sent now, heard later
                queue.append((now[0], m))
                if now[0] > burst[1] and late_rng.random() < 0.02 / a.late[0]:
                    burst[:] = now[0], now[0] + late_rng.uniform(0.5, 1.5)
                part = np.clip(min(now[0] - burst[0], burst[1] - now[0]) / 0.25, 0, 1) if burst[1] > 0 else 0.0
                while queue and queue[0][0] + part * a.late[1] <= now[0] + 1e-9:
                    sent, m = queue.pop(0)
                    m.late = 0.0 if a.late_unknown else now[0] - sent
                    tr.telemetry(m, None if a.late_unknown else sent)
                    given[0] = m
                m = given[0]
            else:
                tr.telemetry(m)
            while (k + 1) / 41 + lat + a.extra_latency <= now[0]:
                k += 1
                if k % a.every or rng.random() < float(dom.frame_drop):
                    continue
                t = k / 41
                i = max(1, np.searchsorted([x[0] for x in poses], t))
                (ta, pa, qa), (tb, pb, qb) = poses[i - 1], poses[min(i, len(poses) - 1)]
                f = 0.0 if tb == ta else np.clip((t - ta) / (tb - ta), 0, 1)
                qq = qa + f * (np.sign(qa @ qb) * qb - qa)
                img = draw(jnp.asarray(pa + f * (pb - pa)), jnp.asarray(qq / np.linalg.norm(qq)), dom, crs)
                small, _, _ = Rn.true_pipeline(np.asarray(img)[None], float(dom.brightness), float(dom.contrast),
                                               float(dom.noise_std), IMAGE, rng=rng)
                fr.new = (t, k, small)
                tr.look()
                if a.frames_dir and k % 2 == 0:
                    pic = cv2.cvtColor((np.clip(small, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    pic = cv2.resize(pic, (640, 480), interpolation=cv2.INTER_CUBIC)
                    for j, (c, conf) in enumerate(zip(*tr.corners)):
                        if conf > tr.conf:
                            cv2.circle(pic, (int(c[0]), int(c[1])), 7, (60, 60, 255) if j < 4 else (60, 255, 60), 2, cv2.LINE_AA)
                    Path(a.frames_dir).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(Path(a.frames_dir) / f"{ep:03d}_{k:04d}.png"), pic)
            if a.truth is not None and tr.filter.ready:
                R_ = np.asarray(V.quat_to_euler(s.body.quat))
                true = State(Rg.T @ (np.asarray(s.body.pos) - gp), Rg.T @ np.asarray(s.body.vel),
                             float((R_[2] - float(crs.yaw[0]) + np.pi) % (2 * np.pi) - np.pi), np.full(12, 0.005), 0.02)
                if a.truth:                                  # the rest as the filter has it
                    e_ = tr.filter.state(now[0])
                    p_, v_ = np.array(true.p if "p" in a.truth else e_.p), np.array(true.v if "v" in a.truth else e_.v)
                    if "height" in a.truth:
                        p_[2] = true.p[2]
                    if "climb" in a.truth:
                        v_[2] = true.v[2]
                    true = e_._replace(p=p_, v=v_)
                tr.state = lambda *_: true
            return m
        # position hold: the vehicle stands where the episode starts until the tracker is sure
        while now[0] < 6.0:
            m = look_and_listen()
            if now[0] > 1.5 and gate_ready(tr.state(), env.half):
                break
            now[0] += 0.02
        found = now[0]
        if gate_ready(tr.state(), env.half):
            phase = GatePhase(pilot, tr, float(dom.hover_thr) + a.hover_error, a.duration * a.laps, env.half, a.hand_over, laps=a.laps, back_lift=a.back_lift, no_brake_below=a.no_brake_below, **(dict(no_brake=None) if a.no_brake_ban else {}), **(dict(lane=None) if a.no_lane else {}), beside=a.beside, seen=a.land_seen)
            if a.round:
                phase = RoundPhase(pilot, tr, float(dom.hover_thr), 20.0 * a.laps, env.half, a.hand_over, laps=a.laps, side=int(env.loop_side),
                                   back=dict(zip(("behind", "beside", "front", "speed", "glance"), a.way)), leave=a.leave, turn=a.turn)
            kicked, limits = not a.kick, Limits(tr, a.limits, a.min_alt) if a.limits else None
            while True:
                if not kicked and (Rg.T @ (np.asarray(s.body.pos) - gp))[0] > -a.kick[0]:
                    kicked, s = True, s.replace(body=s.body.replace(vel=s.body.vel.at[2].add(a.kick[1])))
                kind, out, info = phase.step(now[0], m)
                if limits and kind == "sticks" and (landed := limits(now[0], m)):
                    kind, out = "end", landed
                if kind == "end" and env.guide and isinstance(phase, (GatePhase, RoundPhase)) and out.startswith("through the gate"):
                    phase = LeavePhase(pilot, tr)                    # as the flight tool goes on
                    kind, out, info = phase.step(now[0], m)
                if kind == "sticks" and (a.map_fix or tr.filter.careful):              # as runner.py tells the filter, and the throttle: the policy's own
                    tr.filter.order(now[0], np.radians(30.0) * out[1], np.radians(30.0) * out[2], 5.0 * out[3],
                                    lift=out[0] / (float(dom.hover_thr) + a.hover_error))
                rel = Rg.T @ (np.asarray(s.body.pos) - gp)
                est = info.get("est")
                rows.append([now[0] - found, *rel, *([np.nan] * 3 if est is None else est.p), *(out if kind == "sticks" else [np.nan] * 4),
                             info.get("used", 0), np.nan if est is None else est.age])
                if kind == "end" and a.land and isinstance(phase, GatePhase) and out.startswith("through the gate"):
                    phase = LandPhase(tr, float(dom.hover_thr) + a.hover_error, a.land, tr.filter.hgate, look=a.land_seen)
                    laps_done = int(s.gate)
                    kind, out, info = phase.step(now[0], m)
                if kind == "end":
                    why = out
                    if out == "down at home":
                        p_, v_ = Rg.T @ (np.asarray(s.body.pos) - gp), np.asarray(s.body.vel)
                        landed = [round(float(np.hypot(*(p_[:2] - a.land))), 2), round(float(np.hypot(*v_[:2])), 2), round(float(v_[2]), 2)]
                    break
                if a.drain:
                    s = s.replace(domain=s.domain.replace(vp=s.domain.vp.replace(v_oc=s.domain.vp.v_oc - 0.02 * a.drain)))
                s, _, done, _ = step(s, env.sticks_to_action(jnp.asarray(out, jnp.float32)))
                now[0] += 0.02
                if bool(done):
                    why = {1: "success", 2: "collision", 3: "missed the gate", 4: "flip", 5: "timeout"}[int(s.outcome)]
                    break
                if room and room.touches((*(q := Rg.T @ (np.asarray(s.body.pos) - gp))[:2], -float(s.body.pos[2]))):
                    why = f"collision with the room at {q[0]:+.2f} {q[1]:+.2f}, {-float(s.body.pos[2]):.2f} m up"
                    break
                m = look_and_listen()
        rel = Rg.T @ (np.asarray(s.body.pos) - gp)
        passed = int(s.gate) > 0
        ok = passed and int(s.outcome) in (0, 1) and rel[0] > 0.12 if a.laps == 1 else int(s.gate) >= a.laps and (not a.turn or "laps, " in why and "FLYING" not in why and "guidance" not in why)       # and home
        if a.land:
            ok = landed is not None and int(s.gate) >= a.laps and landed[0] < 0.3 and landed[1] < 0.4
        E = np.array([[r[1] - r[4], r[2] - r[5], r[3] - r[6]] for r in rows if r[1] > -0.3 and np.isfinite(r[4])]).reshape(-1, 3)
        results.append(dict(landed=landed, laps_done=laps_done, bed_gap_cm=round(100 * float(min(over_bed)), 1) if over_bed else None, stand=None if crs.stand is None else [round(float(x), 2) for x in crs.stand], ok=bool(ok), passed=passed, passes=int(s.gate), why=why, found_s=round(found, 2), flight_s=round(now[0] - found, 2),
                            miss_cm=None if not passed else round(100 * float(s.gate_err[0]), 1),
                            err_cm=None if not len(E) else round(100 * float(np.sqrt((E ** 2).sum(1)).max()), 1),
                            hover_duty=round(float(V.hover_duty(dom.vp, V.hover_voltage(dom.vp))), 2)))
        print(ep, json.dumps(results[-1]), flush=True)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            with open(Path(a.out) / f"{ep:03d}.csv", "w", newline="") as g:
                w = csv.writer(g)
                w.writerow("t,u,v,w,est_u,est_v,est_w,thr,roll,pitch,yaw,corners,age".split(","))
                w.writerows([[f"{x:.4f}" for x in r] for r in rows])
            if a.log_camera:
                np.savetxt(Path(a.out) / f"{ep:03d}_camera.csv", views, fmt="%.5f", delimiter=",")
    n = len(results)
    err = [r["err_cm"] for r in results if r["err_cm"] is not None]
    print(f"through the gate and clear of it: {sum(r['ok'] for r in results)} of {n}; crossed the opening: {sum(r['passed'] for r in results)}; "
          f"ended by {dict(Counter(r['why'].split(' (')[0].split(' at ')[0] for r in results))}")
    if err:
        print(f"largest position error within 0.3 m of the gate and behind it: median {np.median(err):.0f} cm, 90 % {np.percentile(err, 90):.0f} cm")
    if a.out:
        (Path(a.out) / "summary.json").write_text(json.dumps(dict(args=vars(a), results=results), indent=1))


if __name__ == "__main__":
    main()
