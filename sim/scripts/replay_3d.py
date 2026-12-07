"""A third-person video of the student flying gate courses in the JAX environment: a chase camera behind the
vehicle (the same ray renderer as the FPV, from another pose), the vehicle drawn to scale with its shadow and
trail, and as insets the degraded FPV frame the policy holds and the top view.

  python scripts/replay_3d.py --out results/replays/student_slow_3d.mp4
  python scripts/replay_3d.py --gates 3 --episodes 6 --only success

Simulation only. Episodes are taken from the fixed seeds in order; `--only success` skips the others (the title
of each episode shows its index, so skipped ones are visible as gaps).
"""
import argparse
import sys
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import student_true_pipeline  # noqa: E402
from replay_baselines import to_h264  # noqa: E402

from stampfly_fpv import config, render as Rn, viz  # noqa: E402
from stampfly_fpv.env import Env  # noqa: E402

W, H = 1280, 720
HFOV_DEG = 80.0
F = 0.5 * W / np.tan(np.radians(HFOV_DEG) / 2)
ARM = 0.029            # [m] motor offset along body x and y (StampFly: about 82 mm between diagonal motors)
PROP_R = 0.016         # [m]
BACK, UP, AHEAD = 0.75, 0.30, 0.30     # [m] chase camera behind and above the vehicle; it looks this far ahead of it
SMOOTH = 0.07          # per 20 ms step


def rot_to_quat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, np.float32)
    return q / np.linalg.norm(q)


def look_at(cam, target):
    """Camera rotation (columns: forward, right, down) in NED looking from cam to target, horizon level."""
    f = target - cam
    f = f / np.linalg.norm(f)
    r = np.cross([0.0, 0.0, 1.0], f)
    r = r / np.linalg.norm(r)
    return np.stack([f, r, np.cross(f, r)], 1)


def quat_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Scene:
    """The room and the gates from an arbitrary camera pose: colour and range per pixel."""

    def __init__(self, env):
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        xy = jnp.asarray(np.stack([(u - W / 2) / F, (v - H / 2) / F], -1).reshape(-1, 2), jnp.float32)
        boxes, room, images, bg = env.boxes, env.room, env.wall_images, env.background

        def render(pos, quat, dom, crs):
            dom = dom.replace(cam_pos=dom.vp.com, cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()),
                              fov_scale=jnp.ones(()))
            col, depth = Rn.render_rays(xy, pos, quat, dom, crs, boxes, room, images=images, bg=bg)
            return col.reshape(H, W, 3), depth.reshape(H, W)
        self._render = jax.jit(render)

    def __call__(self, cam, R, dom, crs):
        col, depth = self._render(jnp.asarray(cam, jnp.float32), jnp.asarray(rot_to_quat(R)), dom, crs)
        return (np.asarray(col) * 255).astype(np.uint8)[..., ::-1].copy(), np.asarray(depth)


class View:
    def __init__(self, cam, R, depth):
        self.cam, self.R, self.depth = cam, R, depth

    def project(self, P):
        """World points (N, 3) -> pixels (N, 2), range (N,), in front of the camera (N,)."""
        P = np.atleast_2d(P)
        pc = (P - self.cam) @ self.R
        z = np.maximum(pc[:, 0], 1e-6)
        px = np.stack([W / 2 + F * pc[:, 1] / z, H / 2 + F * pc[:, 2] / z], 1)
        return px, np.linalg.norm(P - self.cam, axis=1), pc[:, 0] > 0.05

    def visible(self, P, slack=0.03):
        px, rng, front = self.project(P)
        u, v = int(round(px[0, 0])), int(round(px[0, 1]))
        if not front[0] or not (0 <= u < W and 0 <= v < H):
            return False
        return rng[0] <= self.depth[v, u] + slack


def draw_vehicle(img, view, pos, quat):
    Rb = quat_rot(quat)
    to_w = lambda b: pos + np.asarray(b) @ Rb.T  # noqa: E731
    over = img.copy()
    # shadow on the floor (z = 0), straight below
    ring = np.array([[np.cos(a), np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)])
    floor = np.array([pos[0], pos[1], 0.0])
    if view.visible(floor, 0.05):
        px, _, front = view.project(floor + 0.055 * ring)
        if front.all():
            cv2.fillPoly(over, [px.astype(np.int32)], (20, 20, 20), cv2.LINE_AA)
    cv2.addWeighted(over, 0.45, img, 0.55, 0, img)
    if not view.visible(pos):
        return
    motors = [(ARM, ARM, 0.0), (-ARM, ARM, 0.0), (-ARM, -ARM, 0.0), (ARM, -ARM, 0.0)]   # FR, RR, RL, FL
    scale = F / max(np.linalg.norm(pos - view.cam), 0.1)
    thick = max(1, int(round(0.006 * scale)))
    centre, _, _ = view.project(pos)
    for m in motors:
        px, _, front = view.project(to_w(m))
        if front.all():
            cv2.line(img, tuple(centre[0].astype(int)), tuple(px[0].astype(int)), (40, 40, 40), thick, cv2.LINE_AA)
    over = img.copy()
    for m in motors:
        circ = np.array(m) + PROP_R * ring + np.array([0.0, 0.0, -0.008])
        px, _, front = view.project(to_w(circ))
        if front.all():
            col = (60, 60, 235) if m[0] > 0 else (235, 235, 235)       # front props red, rear white (BGR)
            cv2.fillPoly(over, [px.astype(np.int32)], col, cv2.LINE_AA)
            cv2.polylines(img, [px.astype(np.int32)], True, col, 1, cv2.LINE_AA)
    cv2.addWeighted(over, 0.6, img, 0.4, 0, img)
    body = np.array([[0.02, 0.012, -0.004], [-0.02, 0.012, -0.004], [-0.02, -0.012, -0.004], [0.02, -0.012, -0.004]])
    px, _, front = view.project(to_w(body))
    if front.all():
        cv2.fillPoly(img, [px.astype(np.int32)], (30, 140, 240), cv2.LINE_AA)       # orange board
    px, _, front = view.project(to_w([[0.024, 0.0, -0.012]]))                       # the camera, at the nose
    if front.all():
        cv2.circle(img, tuple(px[0].astype(int)), max(2, int(round(0.005 * scale))), (20, 20, 20), -1, cv2.LINE_AA)


def draw_trail(img, view, trail):
    if len(trail) < 2:
        return
    P = np.asarray(trail)
    px, rng, front = view.project(P)
    ok = front & (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    ui, vi = np.clip(px[:, 0].astype(int), 0, W - 1), np.clip(px[:, 1].astype(int), 0, H - 1)
    ok &= rng <= view.depth[vi, ui] + 0.03
    for a in range(len(P) - 1):
        if ok[a] and ok[a + 1]:
            cv2.line(img, (ui[a], vi[a]), (ui[a + 1], vi[a + 1]), (80, 230, 255), 2, cv2.LINE_AA)


class Chase:
    def __init__(self, room):
        self.room = np.asarray(room)
        self.cam = self.head = None

    def __call__(self, pos, yaw):
        h = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        self.head = h if self.head is None else self.head + SMOOTH * 2 * (h - self.head)
        self.head = self.head / np.linalg.norm(self.head)
        want = pos - BACK * self.head + np.array([0.0, 0.0, -UP])
        self.cam = want if self.cam is None else self.cam + SMOOTH * (want - self.cam)
        lim = self.room[:2] / 2 - 0.15
        self.cam[:2] = np.clip(self.cam[:2], -lim, lim)
        self.cam[2] = np.clip(self.cam[2], -self.room[2] + 0.15, -0.15)
        return self.cam.copy(), look_at(self.cam, pos + AHEAD * self.head)


def put(img, text, org, scale=0.6, color=(255, 255, 255)):
    # thickness 2 for the fill: OpenCV spaces thickness-1 glyphs differently, so an outline would not line up
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def inset(img, small, x, y, label):
    h, w = small.shape[:2]
    img[y:y + h, x:x + w] = small
    cv2.rectangle(img, (x - 1, y - 1), (x + w, y + h), (255, 255, 255), 1)
    put(img, label, (x, y - 8), 0.45)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="checkpoints/student_slow/student.pkl")
    ap.add_argument("--gates", type=int, default=3)
    ap.add_argument("--room", default="[9.0,7.0,2.4]")
    ap.add_argument("--circuit", action="store_true", help="the gates in a closed loop, flown for --laps laps")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--override", action="append", default=[], help="more config overrides, e.g. course.gate_spacing=[1.8,1.8]")
    ap.add_argument("--randomise", action="store_true")
    ap.add_argument("--episodes", type=int, default=5, help="episodes in the video")
    ap.add_argument("--only", default=None, help="keep only episodes with this outcome (e.g. success)")
    ap.add_argument("--seed", type=int, default=103)          # evaluate.py CONDITIONS["3gates_nominal"]
    ap.add_argument("--max-tries", type=int, default=24)
    ap.add_argument("--out", default="results/replays/student_slow_3d.mp4")
    args = ap.parse_args()
    ov = [f"course.num_gates={args.gates}", f"course.room={args.room}"]
    if args.circuit:
        ov += ["course.circuit=true", f"course.laps={args.laps}"]
    env = Env(config.load(overrides=ov + args.override), randomize=args.randomise)
    pol = student_true_pipeline(env, args.student)
    scene = Scene(env)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 50, (W, H))
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.max_tries)
    kept, seen = 0, []
    for ei, key in enumerate(keys):
        if kept >= args.episodes:
            break
        recs, meta = viz.record_episode(env, pol, key, keep_clean=False)
        seen.append(meta["outcome"])
        print(ei, meta["outcome"], len(recs), flush=True)
        if args.only and meta["outcome"] != args.only:
            continue
        kept += 1
        crs = jax.tree.map(jnp.asarray, meta["course"])
        dom = jax.tree.map(jnp.asarray, meta["domain"])
        chase, trail, frame = Chase(meta["room"]), [], None
        n_gates = int(meta["course"].num)
        for i, r in enumerate(recs):
            pos = np.asarray(r["pos"], float)
            cam, R = chase(pos, float(r["euler"][2]))
            img, depth = scene(cam, R, dom, crs)
            view = View(cam, R, depth)
            trail.append(pos)
            draw_trail(img, view, trail[-150:])
            draw_vehicle(img, view, pos, np.asarray(r["quat"], float))
            if r["degraded"] is not None:
                inset(img, cv2.resize(r["degraded"], (320, 240), interpolation=cv2.INTER_AREA)[..., ::-1],
                      W - 334, 44, "FPV (VGA, JPEG q75): what the policy sees")
                pin = cv2.resize((r["policy_in"] * 255).astype(np.uint8), (128, 96), interpolation=cv2.INTER_NEAREST)
                inset(img, pin[..., ::-1], W - 334 + 192, 44 + 240 + 28, "policy input 64x48")
            top = cv2.resize(viz._top_view(meta, recs, i), (320, 264), interpolation=cv2.INTER_AREA)
            inset(img, top[..., ::-1], W - 334, H - 278, "top view")
            last = i == len(recs) - 1
            kind = f"circuit of {n_gates} gates, {env.laps} laps" if env.circuit else f"{n_gates} gates"
            put(img, f"student policy (FPV images only), JAX simulation, {kind}, fixed-seed episode {ei}",
                (14, 28), 0.6, (120, 220, 255))
            if env.circuit:
                done = min(r["gate"], n_gates * env.laps - 1)
                where = f"lap {done // n_gates + 1}/{env.laps}  gate {done % n_gates + 1}/{n_gates}"
            else:
                where = f"gate {min(r['gate'] + 1, n_gates)}/{n_gates}"
            put(img, f"t {r['t']:5.2f} s   speed {np.linalg.norm(r['vel']):4.2f} m/s   {where}", (14, H - 44), 0.65)
            put(img, f"sticks  thr {r['sticks'][0]:.2f}  roll {r['sticks'][1]:+.2f}  pitch {r['sticks'][2]:+.2f}  "
                     f"yaw {r['sticks'][3]:+.2f}" + (f"   outcome: {meta['outcome']}" if last else ""),
                (14, H - 16), 0.65)
            vw.write(img)
            frame = img
        for _ in range(40):
            vw.write(frame)
    vw.release()
    to_h264(tmp, out)
    print("episodes seen:", seen, "kept:", kept, "->", out, flush=True)


if __name__ == "__main__":
    main()
