"""Train the gate corner network (gate_corners.CornerNet) on rendered images only.

Every step renders a fresh batch: a random room (a baked background, or the plain room with panels and clutter), a
random camera pose around the gate, random surface colours and light, then the camera's faults (exposure, white
balance, uneven light, motion blur, noise, patches in front). The labels are the projected corners, so nothing is
annotated by hand, and no real picture is used. One image in ten has no gate.

  python scripts/train_corners.py --out checkpoints/corners --override setup=cardboard_table_short_measured
"""
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv import config, course as C, gate_corners as GC, render as Rn  # noqa: E402
from stampfly_fpv.env import Env  # noqa: E402


def rot(yaw, pitch, roll):
    """Camera (x right, y down, z forward) -> gate frame."""
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (jnp.cos, jnp.sin))
    fwd = jnp.array([cy * cp, sy * cp, -sp])
    right0 = jnp.array([-sy, cy, 0.0])
    right = cr * right0 + sr * jnp.cross(fwd, right0)
    return jnp.stack([right, jnp.cross(fwd, right), fwd], 1)


def sample_pose(key, height):
    """Camera pose in the gate frame: most look roughly at the gate from up to 1.8 m, some anywhere."""
    k = jax.random.split(key, 8)
    u = lambda i, lo, hi: jax.random.uniform(k[i], (), minval=lo, maxval=hi)      # noqa: E731
    d = u(0, 0.08, 1.8)
    p = jnp.array([-d, u(1, -1, 1) * (0.18 + 0.35 * d), u(2, -1, 1) * (0.2 + 0.4 * d)])
    p = p.at[2].set(jnp.clip(p[2], height - 1.5, height - 0.05))                   # above the floor (w is down)
    look = jax.random.bernoulli(k[3], 0.8)
    yaw = jnp.where(look, -jnp.arctan2(p[1], d + 0.3) * u(4, 0.0, 1.0), 0.0) + u(5, -1, 1) * jnp.where(look, 0.25, 0.7)
    return p, rot(yaw, u(6, -0.35, 0.3), 0.12 * jax.random.normal(k[7]))


def sample_loop_pose(key, height):
    """Camera pose in the gate frame on a lap round the gate: anywhere from nearly edge-on to head-on, turning towards
    the gate, which is often only partly in view. The way back behind the gate is the same picture: a gate looks from
    behind as it does from in front (gate_filter.py P_rear)."""
    k = jax.random.split(key, 7)
    u = lambda i, lo, hi: jax.random.uniform(k[i], (), minval=lo, maxval=hi)      # noqa: E731
    d, side = u(0, 0.3, 1.9), u(1, -1, 1) * np.radians(80)
    p = jnp.array([-jnp.maximum(d * jnp.cos(side), 0.06), d * jnp.sin(side), u(2, -1, 1) * 0.35])
    p = p.at[2].set(jnp.clip(p[2], height - 1.5, height - 0.05))
    yaw = -side + u(3, -1, 1) * 0.7
    return p, rot(yaw, u(4, -0.4, 0.3), 0.15 * jax.random.normal(k[5]))


def line_kernels(n=7):
    """Motion blur: line kernels of length 1..n in 8 directions."""
    ks = []
    for L in range(1, n + 1, 2):
        for a in range(8):
            t = np.linspace(-(L - 1) / 2, (L - 1) / 2, 4 * L)
            K = np.zeros((n, n))
            for x, y in zip(t * np.cos(a * np.pi / 8), t * np.sin(a * np.pi / 8)):
                K[int(round(y + n // 2)), int(round(x + n // 2))] += 1
            ks.append(K / K.sum())
    return jnp.asarray(np.array(ks), jnp.float32)


KERNELS = line_kernels()


def photometric(key, img):
    k = jax.random.split(key, 14)
    H, W, _ = img.shape
    u = lambda i, lo, hi, s=(): jax.random.uniform(k[i], s, minval=lo, maxval=hi)      # noqa: E731
    # patches in front of everything (hands, furniture edges, dropped blocks)
    yy, xx = jnp.mgrid[0:H, 0:W]
    for j in range(2):
        kk = jax.random.split(k[j], 6)
        v = [jax.random.uniform(q) for q in kk[:4]]
        inside = (jnp.abs(xx - v[0] * W) < 4 + 26 * v[2]) & (jnp.abs(yy - v[1] * H) < 4 + 26 * v[3])
        on = jax.random.bernoulli(kk[4], 0.25)
        img = jnp.where((inside & on)[..., None], jax.random.uniform(kk[5], (3,)), img)
    light = jax.image.resize(u(2, 0.55, 1.45, (4, 5, 1)), (H, W, 1), "cubic")            # uneven light
    grain = jax.image.resize(jax.random.normal(k[3], (H // 4, W // 4, 1)), (H, W, 1), "linear") * u(4, 0.0, 0.08)
    img = img * light * (1 + grain) * jnp.exp(u(5, -1.0, 0.9)) * u(6, 0.85, 1.15, (3,))
    img = jnp.clip(img, 0.0, 1.0) ** u(7, 0.7, 1.5)
    ker = KERNELS[jax.random.randint(k[8], (), 0, KERNELS.shape[0])]
    img = jax.lax.conv_general_dilated(img.transpose(2, 0, 1)[:, None], ker[None, None], (1, 1), "SAME")[:, 0].transpose(1, 2, 0)
    img = (img - 0.5) * u(9, 0.7, 1.25) + 0.5 + u(10, -0.08, 0.08)
    img = img + u(11, 0.0, 0.05) * jax.random.normal(k[12], img.shape)
    return jnp.clip(img, 0.0, 1.0)


def posts_past_the_bars(boxes, e):
    """The frame's left and right bars as whole posts, reaching e [m] past the top and bottom bars, as on a frame
    made of two posts and two cross bars. The labelled outer corners stay where the bars' edges meet the posts'."""
    o = boxes[1, 1, 2]
    return boxes.at[2:4, 0, 2].set(-o - e).at[2:4, 1, 2].set(o + e)


def above_the_stand(p, stand, below):
    """A camera over the stand's top is above it, not in it or under it."""
    over = (p[0] > -stand[1] - 0.05) & (jnp.abs(p[1]) < stand[3] + 0.05)
    return p.at[2].set(jnp.where(over, jnp.minimum(p[2], below - 0.04), p[2]))


def hidden_by_the_stand(p, P, stand, below, thickness):
    """Which of the corners P (8, 3) the stand's top hides from a camera at p (gate frame)."""
    to = P.at[:, 2].add(-0.003) - p                      # the lowest corners rest on the top itself
    o = jnp.broadcast_to(p, to.shape)
    f, b, s = stand[1:4]
    tb, _ = Rn._box_hits(o, to, jnp.array([[-f, -s, below]]), jnp.array([[b, s, below + thickness]]))
    td, _ = Rn._disc_hits(o, to, f, below, below + thickness)
    return jnp.where(stand[0] > 0.5, td, tb[:, 0]) < 0.99


def print_on_frame(key, col, pts, plain, half, outer, thick):
    """A frame made of printed boxes (milk cartons, parcels) and tape instead of one plain material: pieces of a few
    colours, fixed to the frame, with the shading of the plain one. col (N, 3): the picture of a frame of colour `plain`;
    pts (N, 3): what each pixel sees, in the gate frame; half, outer, thick: half the opening, the frame and its depth."""
    k = jax.random.split(key, 7)
    e = 0.002
    r = jnp.maximum(jnp.abs(pts[:, 1]), jnp.abs(pts[:, 2]))
    on = (jnp.abs(pts[:, 0]) < thick + e) & (r > half - e) & (jnp.abs(pts[:, 1]) < outer + 0.04) & (jnp.abs(pts[:, 2]) < outer + e)
    size = jax.random.uniform(k[0], (3,), minval=0.012, maxval=0.09)
    cell = jnp.floor((pts + 10.0 + jax.random.uniform(k[1], (3,))) / size).astype(jnp.int32)
    which = jax.random.choice(k[2], 4, (997,), p=jnp.array([0.55, 0.2, 0.15, 0.1]))
    colours = jax.random.uniform(k[3], (4, 3), minval=0.02, maxval=0.95)
    colours = colours.at[0].set(jnp.where(jax.random.bernoulli(k[4], 0.6), jax.random.uniform(k[5], (), minval=0.6, maxval=0.95), colours[0]))
    c = colours[which[(cell @ jnp.array([73, 179, 283])) % 997]]
    shade = col.sum(1) / jnp.maximum(plain.sum(), 1e-3)
    return jnp.where(on[:, None], jnp.clip(c * shade[:, None], 0.0, 1.0), col)


def make_sampler(env, cam, photos=None, photo_prob=0.0, print_prob=0.0, loop_prob=0.0, loop_pose=sample_loop_pose):
    """photos (N, h, w, 3) uint8, larger than 240 x 320: sharp pictures without a gate. In photo_prob of the images
    the rendered gate and its table are drawn over a random cut of one. A background that is always softer than the
    gate teaches the network to look for sharp edges, not for gates. In print_prob of them the frame is printed."""
    xy = Rn.pixel_rays(cam, 640, 480)
    P = jnp.asarray(GC.corner_points(env.cc), jnp.float32)

    def cut(key):
        k = jax.random.split(key, 5)
        n, h, w, _ = photos.shape
        i = jax.random.randint(k[0], (), 0, n)
        a = jax.lax.dynamic_slice(photos, (i, jax.random.randint(k[1], (), 0, h - 239), jax.random.randint(k[2], (), 0, w - 319), 0),
                                  (1, 240, 320, 3))[0].astype(jnp.float32) / 255
        return jnp.where(jax.random.bernoulli(k[3]), a[:, ::-1], a) * jnp.exp(jax.random.uniform(k[4], (), minval=-0.7, maxval=0.7))

    def one(key):
        kd, kc, kp, kl, kg, kf, kn, ke, kb, ku = jax.random.split(key, 10)
        dom, crs = env.sample_domain(kd), C.sample(kc, env.cc, True, env.rc)
        p, R = sample_pose(kp, -crs.pos[0, 2])
        if loop_prob > 0:
            on_a_lap = jax.random.bernoulli(jax.random.fold_in(key, 80), loop_prob)
            p, R = jax.tree.map(lambda a, b: jnp.where(on_a_lap, a, b), loop_pose(kp, -crs.pos[0, 2]), (p, R))
        below = env.boxes[1, 1, 2]                                                          # the frame's lower edge
        if crs.stand is not None:
            p = above_the_stand(p, crs.stand, below)
        # the gate against the light: its brightness is drawn apart from the room's
        lum = jnp.exp(jax.random.uniform(kl, (2,), minval=-1.9, maxval=0.4))
        dom = dom.replace(gate_rgb=dom.gate_rgb * lum[0], table_rgb=dom.table_rgb * lum[1], cam_pos=dom.vp.com,
                          cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()), wb=jnp.ones(3))
        fov = jax.random.uniform(kf, (), minval=0.97, maxval=1.03)
        gate = jax.random.bernoulli(kg, 0.9)
        crs = crs.replace(num=jnp.where(gate, crs.num, 0))
        Rg = C.gate_rot(crs.yaw[0])
        Rw = Rg @ R
        q = quat(jnp.stack([Rw[:, 2], Rw[:, 0], Rw[:, 1]], 1))
        dom = dom.replace(fov_scale=fov)
        boxes = posts_past_the_bars(env.boxes, jax.random.uniform(ke, (), minval=0.0, maxval=0.035))
        pos = crs.pos[0] + Rg @ p
        col, depth = Rn.render_rays(xy, pos, q, dom, crs, boxes, env.room, images=env.wall_images, bg=env.background)
        if print_prob > 0:
            ray = jnp.concatenate([xy / fov, jnp.ones((xy.shape[0], 1))], 1)
            pts = p + (ray / jnp.linalg.norm(ray, axis=1, keepdims=True)) @ R.T * depth[:, None]
            half = env.cc["gate_inner"] / 2
            lit = jnp.exp(jax.random.uniform(jax.random.fold_in(key, 77), (), minval=-1.9, maxval=0.4))
            printed = print_on_frame(jax.random.fold_in(key, 78), col, pts, dom.gate_rgb / lit, half, half + env.cc["gate_border"],
                                     env.cc["gate_depth"] / 2)
            col = jnp.where(gate & jax.random.bernoulli(jax.random.fold_in(key, 79), print_prob), printed, col)
        small = lambda a: a.reshape((240, 2, 320, 2) + a.shape[1:]).mean((1, 3))          # noqa: E731
        img = small(col)
        if photos is not None:
            _, empty = Rn.render_rays(xy, pos, q, dom, crs.replace(num=jnp.zeros_like(crs.num)), boxes, env.room,
                                      images=env.wall_images, bg=env.background)
            mask = (depth < empty - 1e-3).astype(jnp.float32)                              # the gate and its table
            over = small(col * mask[:, None]) + (1 - small(mask))[..., None] * jnp.clip(cut(kb), 0, 1)
            img = jnp.where(jax.random.bernoulli(ku, photo_prob), over, img)
        uv, _ = GC.project(P, p, R, cam, fov_scale=fov)
        if crs.stand is not None:
            hid = hidden_by_the_stand(p, P, crs.stand, below, env.cc["table"]["thickness"])
            uv = jnp.where(hid[:, None], -1e4, uv)
        return photometric(kn, img), jnp.where(gate, uv, -1e4)
    return one


def quat(R):
    """Rotation matrix -> unit quaternion (jax, by the largest of the four components)."""
    t = jnp.array([1 + R[0, 0] + R[1, 1] + R[2, 2], 1 + R[0, 0] - R[1, 1] - R[2, 2],
                   1 - R[0, 0] + R[1, 1] - R[2, 2], 1 - R[0, 0] - R[1, 1] + R[2, 2]])
    q = jnp.stack([jnp.array([t[0], R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]),
                   jnp.array([R[2, 1] - R[1, 2], t[1], R[1, 0] + R[0, 1], R[0, 2] + R[2, 0]]),
                   jnp.array([R[0, 2] - R[2, 0], R[1, 0] + R[0, 1], t[2], R[2, 1] + R[1, 2]]),
                   jnp.array([R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[2, 1] + R[1, 2], t[3]])])[jnp.argmax(t)]
    return q / jnp.linalg.norm(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/corners")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="start from this corners.pkl")
    ap.add_argument("--photos", help=".npz with rgb (N, h, w, 3) uint8, h > 240, w > 320: sharp photos without the gate")
    ap.add_argument("--photo-prob", type=float, default=0.7)
    ap.add_argument("--print-prob", type=float, default=0.0, help="share of images with a frame of printed boxes (milk cartons)")
    ap.add_argument("--loop-prob", type=float, default=0.0, help="share of images as seen on a lap round the gate: up to 80 deg from the side")
    ap.add_argument("--preview", help="write a sheet of training images with their labels here and stop")
    ap.add_argument("--override", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.override)
    env, cam = Env(cfg, randomize=True), cfg["camera"]
    photos = jnp.asarray(np.load(a.photos)["rgb"]) if a.photos else None
    one = make_sampler(env, cam, photos, a.photo_prob, a.print_prob, a.loop_prob)
    sample = jax.jit(jax.vmap(one))
    if a.preview:
        import cv2
        im, uv = (np.asarray(x) for x in sample(jax.random.split(jax.random.PRNGKey(a.seed), 24)))
        tiles = []
        for i, q in zip(im, uv):
            g = cv2.cvtColor((i * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            for j, (x, y) in enumerate(q / 2):
                if 0 < x < 320 and 0 < y < 240:
                    cv2.circle(g, (int(x), int(y)), 3, (0, 0, 255) if j < 4 else (0, 255, 0), 1)
            tiles.append(g)
        cv2.imwrite(a.preview, np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, 24, 6)]))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    net = GC.CornerNet(width=a.width)
    key = jax.random.PRNGKey(a.seed)
    params = net.init(key, jnp.zeros((1, 240, 320, 3)))
    if a.init:
        params = pickle.load(open(a.init, "rb"))["params"]
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(optax.warmup_cosine_decay_schedule(0, a.lr, 500, a.steps, a.lr * 0.02), weight_decay=1e-4))
    opt = tx.init(params)
    heat = jax.vmap(lambda uv: GC.make_heatmaps(uv, (120, 160), cam))

    @jax.jit
    def step(params, opt, key):
        img, uv = jax.vmap(one)(jax.random.split(key, a.batch))
        h = heat(uv)

        def loss_fn(p):
            z = net.apply(p, img)
            return jnp.mean((1 + 60 * h) * optax.sigmoid_binary_cross_entropy(z, h)), z
        (l, z), g = jax.value_and_grad(loss_fn, has_aux=True)(params)
        up, opt = tx.update(g, opt, params)
        q, conf = jax.vmap(lambda m: GC.decode(jax.nn.sigmoid(m), cam))(z)
        vis = (uv[..., 0] > 0) & (uv[..., 0] < 639) & (uv[..., 1] > 0) & (uv[..., 1] < 479)
        err, hit = jnp.linalg.norm(q - uv, axis=-1), conf > 0.4
        good = vis & hit & (err < 8)
        m = jnp.array([l, good.sum() / vis.sum(), (hit & ~good).sum() / jnp.maximum(hit.sum(), 1),
                       jnp.sum(jnp.where(good, err, 0)) / jnp.maximum(good.sum(), 1)])
        return optax.apply_updates(params, up), opt, m
    t0, acc = time.time(), []
    log = csv.writer(open(out / "train_log.csv", "w", newline=""))
    log.writerow(["step", "wall_s", "loss", "recall_8px", "false_rate", "err_px"])
    for i in range(1, a.steps + 1):
        key, k = jax.random.split(key)
        params, opt, m = step(params, opt, k)
        acc.append(m)
        if i % 500 == 0 or i == a.steps:
            v = np.mean(np.array(jax.device_get(acc)), 0)
            acc = []
            log.writerow([i, round(time.time() - t0, 1)] + [round(float(x), 4) for x in v])
            print(f"step {i} {time.time() - t0:.0f}s loss {v[0]:.4f} recall {v[1]:.3f} false {v[2]:.3f} err {v[3]:.2f}px", flush=True)
            pickle.dump(dict(params=jax.device_get(params), width=a.width, step=i), open(out / "corners.pkl", "wb"))
    print("== done ==", flush=True)


if __name__ == "__main__":
    main()
