"""Episode recording and replay video: top view, synthetic FPV (clean vs VGA-q75-degraded, and the policy input),
gates, trajectory, sticks (sent and as the firmware used them) and the delay buffer (stick ring and camera
frames in flight)."""
import cv2
import jax
import jax.numpy as jnp
import numpy as np

from . import course as C
from . import render as Rn
from . import vehicle as V
from .env import OUTCOMES

W, H = 1280, 720
EXPOSURE_SUBFRAMES = 3


class FrameRenderer:
    """Renders the frame the policy sees: VGA sub-frames across the exposure -> true pipeline."""

    def __init__(self, env):
        self.env = env
        cam = env.cfg["camera"]
        self.cam = cam
        self.xy_vga = Rn.pixel_rays(cam, cam["width"], cam["height"], 1)
        self.pw, self.ph = cam["policy_width"], cam["policy_height"]
        self.quality = cam["jpeg_quality"]
        boxes, room, images, bg = env.boxes, env.room, env.wall_images, env.background
        w, h = cam["width"], cam["height"]

        def vga(poss, quats, dom, crs):
            return jax.vmap(lambda p, q: Rn.render_image(self.xy_vga, w, h, 1, p, q, dom, crs, boxes, room,
                                                         images=images, bg=bg))(poss, quats)
        self._vga = jax.jit(vga)
        self.rng = np.random.default_rng(0)

    def poses(self, s, fi):
        backs = np.linspace(int(fi["back_exposure"]), int(fi["back"]), EXPOSURE_SUBFRAMES).round().astype(int)
        ps, qs = zip(*[self.env.pose_back(s, jnp.asarray(b)) for b in backs])
        return jnp.stack(ps), jnp.stack(qs)

    def __call__(self, s, fi):
        ps, qs = self.poses(s, fi)
        subs = np.asarray(self._vga(ps, qs, s.domain, s.course))
        d = s.domain
        small, dec, nbytes = Rn.true_pipeline(subs, float(d.brightness), float(d.contrast), float(d.noise_std),
                                              (self.pw, self.ph), self.quality, self.rng)
        clean = subs[-1]
        return clean, dec, small, nbytes


def record_episode(env, policy, key, frames=True, max_steps=None, keep_clean=True):
    """Run one episode with policy(env, s, key) -> action (it may also be a callable taking an obs dict, see
    train scripts) and record everything needed for the replay. keep_clean=False drops the undegraded camera
    image from the record (a long episode otherwise holds gigabytes of them)."""
    s = env.reset(key)
    step = jax.jit(env.step)
    finfo = jax.jit(env.frame_info)
    fr = FrameRenderer(env) if frames else None
    recs = []
    last_k = -2
    img = (None, None, None, 0)
    n = env.max_steps if max_steps is None else max_steps
    keys = jax.random.split(key, n)
    for i in range(n):
        fi = jax.tree.map(np.asarray, finfo(s))
        if frames and int(fi["k"]) != last_k and bool(fi["have"]):
            img = fr(s, fi)
            last_k = int(fi["k"])
        a = policy(env, s, keys[i], img[2] if frames else None, fi)
        ring_sent = np.asarray(s.stick_ring)
        s2, r, d, info = step(s, a)
        e = np.asarray(V.quat_to_euler(s2.body.quat))
        recs.append(dict(
            t=float(s2.tick) * env.ctrl_dt, pos=np.asarray(s2.body.pos), quat=np.asarray(s2.body.quat), euler=e,
            vel=np.asarray(s2.body.vel), omega=np.asarray(s2.body.omega), sticks=np.asarray(env.action_to_sticks(a)),
            used=np.asarray(info["sticks_used"]), reward=float(r), gate=int(s2.gate), outcome=int(s2.outcome),
            vbat=float(s2.vbat), frame_k=int(fi["k"]), frame_age=float(fi["age"]), frame_capture=float(fi["capture"]),
            frame_arrival=float(fi["arrival"]), clean=img[0] if keep_clean else None, degraded=img[1], policy_in=img[2], jpeg_bytes=img[3],
            ring=ring_sent))
        s = s2
        if bool(d):
            break
    meta = dict(course=jax.tree.map(np.asarray, s.course), domain=jax.tree.map(np.asarray, s.domain),
                outcome=OUTCOMES[int(s.outcome)], gate_err=np.asarray(s.gate_err), pass_time=float(s.pass_time),
                start=dict(pos=np.asarray(env.reset(key).body.pos)), control_delay=float(s.domain.control_delay_ticks)
                * env.ctrl_dt, cam_latency=float(s.domain.cam_latency), fps=env.fps, ctrl_dt=env.ctrl_dt,
                n_ctrl=env.n_ctrl, room=np.asarray(env.room), boxes=np.asarray(env.boxes), half=env.half,
                frame_drop=float(s.domain.frame_drop), circuit=env.circuit, laps=env.laps)
    return recs, meta


# ------------------------------------------------------------------------------------------ drawing
def _put(img, text, org, scale=0.5, color=(235, 235, 235), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _top_view(meta, recs, i, size=(400, 330)):
    w, h = size
    img = np.full((h, w, 3), 28, np.uint8)
    room = meta["room"]
    sc = min((w - 20) / room[1], (h - 40) / room[0])

    def to_px(p):   # NED x (north) up, y (east) right
        return int(w / 2 + p[1] * sc), int(h / 2 + 10 - p[0] * sc)
    cv2.rectangle(img, to_px([room[0] / 2, -room[1] / 2]), to_px([-room[0] / 2, room[1] / 2]), (90, 90, 90), 1)
    crs = meta["course"]
    for g in range(int(crs.num)):
        c, yaw = crs.pos[g], crs.yaw[g]
        n = np.array([np.cos(yaw), np.sin(yaw)])
        v = np.array([-n[1], n[0]])
        o = meta["half"] + 0.06
        if meta.get("circuit"):      # the gate aimed at now, the others
            col = (60, 140, 255) if g == recs[i]["gate"] % int(crs.num) else (120, 120, 120)
        else:
            col = (60, 140, 255) if g >= recs[i]["gate"] else (90, 200, 90)
        cv2.line(img, to_px(c[:2] - v * o), to_px(c[:2] + v * o), col, 3)
        cv2.arrowedLine(img, to_px(c[:2]), to_px(c[:2] + n * 0.35), col, 1, tipLength=0.3)
        _put(img, str(g + 1), to_px(c[:2] + v * (o + 0.15)), 0.45, col)
    pts = np.array([to_px(r["pos"]) for r in recs[: i + 1]], np.int32)
    if meta.get("circuit"):
        pts = pts[-400:]             # the last 8 s: laps would paint over each other
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (230, 200, 60), 1, cv2.LINE_AA)
    p = recs[i]["pos"]
    yaw = recs[i]["euler"][2]
    cv2.circle(img, to_px(p), 5, (255, 255, 255), -1)
    cv2.arrowedLine(img, to_px(p), to_px(p[:2] + 0.4 * np.array([np.cos(yaw), np.sin(yaw)])), (255, 255, 255), 2,
                    tipLength=0.3)
    _put(img, "top view (N up, E right)", (8, 16), 0.45)
    _put(img, f"height {-p[2]:.2f} m  speed {np.linalg.norm(recs[i]['vel']):.2f} m/s", (8, h - 8), 0.45)
    return img


def _sticks_panel(recs, i, meta, size=(520, 200)):
    w, h = size
    img = np.full((h, w, 3), 24, np.uint8)
    names = ["thr", "roll", "pitch", "yaw"]
    cols = [(80, 200, 255), (120, 255, 120), (255, 160, 90), (220, 120, 255)]
    span = 2.0
    t_now = recs[i]["t"]
    lo = max(0, i - int(span / (meta["n_ctrl"] * meta["ctrl_dt"])))
    rows = h // 4
    for j in range(4):
        y0 = j * rows
        cv2.line(img, (60, y0 + rows // 2), (w - 70, y0 + rows // 2), (60, 60, 60), 1)
        _put(img, names[j], (6, y0 + rows // 2 + 5), 0.45, cols[j])
        pts_s, pts_u = [], []
        for k in range(lo, i + 1):
            r = recs[k]
            x = 60 + (w - 130) * (1 - (t_now - r["t"]) / span)
            val = r["sticks"][j] * 2 - 1 if j == 0 else r["sticks"][j]
            pts_s.append((int(x), int(y0 + rows / 2 - val * (rows / 2 - 4))))
            for q, u in enumerate(r["used"]):
                tq = r["t"] - (meta["n_ctrl"] - 1 - q) * meta["ctrl_dt"]
                xq = 60 + (w - 130) * (1 - (t_now - tq) / span)
                uv = u[j] * 2 - 1 if j == 0 else u[j]
                pts_u.append((int(xq), int(y0 + rows / 2 - uv * (rows / 2 - 4))))
        if len(pts_s) > 1:
            cv2.polylines(img, [np.array(pts_s, np.int32)], False, (110, 110, 110), 1)
            cv2.polylines(img, [np.array(pts_u, np.int32)], False, cols[j], 1, cv2.LINE_AA)
        cur = recs[i]["sticks"][j]
        bar = cur * 2 - 1 if j == 0 else cur
        x0 = w - 60
        cv2.rectangle(img, (x0, y0 + 4), (x0 + 50, y0 + rows - 4), (60, 60, 60), 1)
        xm = x0 + 25
        cv2.rectangle(img, (xm, y0 + rows // 2 - 6), (int(xm + bar * 25), y0 + rows // 2 + 6), cols[j], -1)
        _put(img, f"{cur:+.2f}", (x0 + 2, y0 + rows - 6), 0.35)
    _put(img, "sticks: grey = sent by the policy, colour = used by the firmware (after the control delay)",
         (6, h - 4), 0.35, (180, 180, 180))
    return img


def _delay_panel(recs, i, meta, size=(520, 150)):
    """Timeline of the last 160 ms: stick packets (50 Hz), the firmware's use (control delay), camera frames
    (capture -> arrival), the frame the policy holds now."""
    w, h = size
    img = np.full((h, w, 3), 24, np.uint8)
    span = 0.16
    t = recs[i]["t"]
    x = lambda tt: int(40 + (w - 60) * (1 - (t - tt) / span))  # noqa: E731
    cv2.line(img, (40, 40), (w - 20, 40), (80, 80, 80), 1)
    cv2.line(img, (40, 95), (w - 20, 95), (80, 80, 80), 1)
    _put(img, "sticks", (2, 44), 0.38)
    _put(img, "camera", (2, 99), 0.38)
    dly = meta["control_delay"]
    for k in range(max(0, i - 10), i + 1):
        ts = recs[k]["t"] - meta["n_ctrl"] * meta["ctrl_dt"]
        if t - ts <= span:
            cv2.circle(img, (x(ts), 40), 4, (200, 200, 200), -1)
            if ts + dly <= t:
                cv2.arrowedLine(img, (x(ts), 40), (x(ts + dly), 58), (120, 255, 120), 1, tipLength=0.25)
    fps, lat = meta["fps"], meta["cam_latency"]
    seen = set()
    for k in range(max(0, i - 10), i + 1):
        kk, cap, arr = recs[k]["frame_k"], recs[k]["frame_capture"], recs[k]["frame_arrival"]
        if kk < 0 or kk in seen or t - cap > span:
            continue
        seen.add(kk)
        col = (60, 200, 255) if kk == recs[i]["frame_k"] else (130, 130, 130)
        cv2.circle(img, (x(cap), 95), 4, col, -1)
        cv2.arrowedLine(img, (x(cap), 95), (x(arr), 118), col, 1, tipLength=0.2)
    cv2.line(img, (x(t), 20), (x(t), 125), (255, 255, 255), 1)
    _put(img, "now", (x(t) - 14, 16), 0.35)
    _put(img, f"control delay {dly * 1000:.1f} ms   camera latency {lat * 1000:.0f} ms + jitter   "
              f"frame age now {recs[i]['frame_age'] * 1000:.0f} ms   drop p={meta['frame_drop']:.3f}",
         (6, h - 10), 0.36, (200, 200, 200))
    return img


def compose(recs, meta, i, title=""):
    img = np.full((H, W, 3), 16, np.uint8)
    r = recs[i]
    fw, fh = 420, 315
    if r["clean"] is not None:
        clean = cv2.resize((r["clean"] * 255).astype(np.uint8), (fw, fh), interpolation=cv2.INTER_AREA)
        deg = cv2.resize(r["degraded"], (fw, fh), interpolation=cv2.INTER_AREA)
        pin = cv2.resize((r["policy_in"] * 255).astype(np.uint8), (192, 144), interpolation=cv2.INTER_NEAREST)
        img[30:30 + fh, 10:10 + fw] = clean[..., ::-1]
        img[30:30 + fh, 440:440 + fw] = deg[..., ::-1]
        img[30 + fh - 144:30 + fh, 440 + fw - 192:440 + fw] = pin[..., ::-1]
        cv2.rectangle(img, (440 + fw - 192, 30 + fh - 144), (440 + fw, 30 + fh), (255, 255, 255), 1)
    _put(img, "synthetic FPV, clean (the frame the policy holds now)", (10, 22), 0.45)
    _put(img, f"VGA JPEG q75 (XIAO q8), blur, noise: {r['jpeg_bytes'] / 1000:.1f} kB; inset 64x48 = policy input",
         (440, 22), 0.45)
    top = _top_view(meta, recs, i)
    img[20:20 + top.shape[0], 870:870 + top.shape[1]] = top[..., ::-1]
    st = _sticks_panel(recs, i, meta)
    img[355:355 + st.shape[0], 10:10 + st.shape[1]] = st[..., ::-1]
    dl = _delay_panel(recs, i, meta)
    img[560:560 + dl.shape[0], 10:10 + dl.shape[1]] = dl[..., ::-1]
    d = meta["domain"]
    info = [title, f"t = {r['t']:.2f} s   gate {min(r['gate'] + 1, int(meta['course'].num))}/{int(meta['course'].num)}",
            f"outcome: {meta['outcome'] if i == len(recs) - 1 else 'running'}",
            f"roll {np.degrees(r['euler'][0]):+5.1f}  pitch {np.degrees(r['euler'][1]):+5.1f}  "
            f"yaw {np.degrees(r['euler'][2]):+6.1f} deg",
            f"battery {r['vbat']:.2f} V (terminal)", "",
            "domain of this episode:",
            f"  mass {float(d.vp.mass) * 1000:.1f} g   eta {float(d.vp.eta):.3f}",
            f"  CoM [{', '.join(f'{c * 1000:+.1f}' for c in d.vp.com)}] mm",
            f"  camera pitch {np.degrees(float(d.cam_pitch)):+.1f} deg  exposure {float(d.exposure) * 1000:.0f} ms",
            f"  hover throttle {float(d.hover_thr):.3f}"]
    for k, line in enumerate(info):
        _put(img, line, (560, 380 + 22 * k), 0.5 if k else 0.55, (255, 255, 255) if k else (120, 220, 255))
    return img


def write_video(recs, meta, path, title="", fps=50):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(len(recs)):
        vw.write(compose(recs, meta, i, title))
    for _ in range(fps):         # hold the last frame for a second
        vw.write(compose(recs, meta, len(recs) - 1, title))
    vw.release()
