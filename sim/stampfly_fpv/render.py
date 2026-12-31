"""Synthetic FPV images: a JAX ray caster for a textured room and the gates, through the XIAO camera model
(VGA intrinsics with k1/k2 radial distortion, mounting pitch/roll and position), plus two degradation paths:

  surrogate (training, JAX, policy resolution): blur across the exposure (two poses), brightness / contrast,
      sensor noise, 8-bit quantisation. Cheap enough to run inside the vmapped rollout.
  true (evaluation and visualisation, numpy + OpenCV): VGA render averaged over sub-poses across the exposure,
      brightness / contrast / noise at VGA, JPEG encode/decode at libjpeg quality 75 (= XIAO q8, measured from
      its DQT), then area downsampling to the policy resolution, as the host would do.
"""
import functools

import cv2
import jax
import jax.numpy as jnp
import numpy as np

from . import background as BG
from . import course as C
from . import vehicle as V



def undistort_points(xd, yd, k1, k2, iters=20):
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        f = 1 + k1 * r2 + k2 * r2 * r2
        x, y = xd / f, yd / f
    return x, y


def pixel_rays(cam, width, height, ss=1):
    """Normalised undistorted image coordinates (N, 2) for the pixel centres of a width x height image that is
    the area-downsample of the sensor image (cam: cfg['camera']), with ss x ss supersamples per pixel.
    Row-major (y, x, sub)."""
    sx, sy = cam["width"] / width, cam["height"] / height
    offs = (np.arange(ss) + 0.5) / ss
    u = (np.arange(width)[:, None] + offs[None]).reshape(-1) * sx - 0.5
    v = (np.arange(height)[:, None] + offs[None]).reshape(-1) * sy - 0.5
    uu, vv = np.meshgrid(u, v)
    xd = (uu - cam["cx"]) / cam["fx"]
    yd = (vv - cam["cy"]) / cam["fy"]
    x, y = undistort_points(xd, yd, cam["k1"], cam["k2"])
    if ss > 1:   # reorder so that the ss x ss samples of a pixel are contiguous
        x = x.reshape(height, ss, width, ss).transpose(0, 2, 1, 3).reshape(-1)
        y = y.reshape(height, ss, width, ss).transpose(0, 2, 1, 3).reshape(-1)
    return jnp.asarray(np.stack([x.reshape(-1), y.reshape(-1)], 1), jnp.float32)


def _room_hit(o, d, room):
    lo = jnp.array([-room[0] / 2, -room[1] / 2, -room[2]])
    hi = jnp.array([room[0] / 2, room[1] / 2, 0.0])
    dd = jnp.where(jnp.abs(d) < 1e-9, 1e-9, d)
    t = jnp.where(dd > 0, (hi - o) / dd, (lo - o) / dd)
    ax = jnp.argmin(t, axis=-1)
    return jnp.min(t, axis=-1), ax


def _box_hits(o, d, bmin, bmax):
    """o, d: (N, 3) local rays; bmin/bmax: (B, 3). Returns t (N, B) (inf if no hit) and the hit axis."""
    dd = jnp.where(jnp.abs(d) < 1e-9, 1e-9, d)[:, None]
    t1 = (bmin[None] - o[:, None]) / dd
    t2 = (bmax[None] - o[:, None]) / dd
    tn = jnp.minimum(t1, t2)
    tf = jnp.maximum(t1, t2)
    tnear = jnp.max(tn, -1)
    tfar = jnp.min(tf, -1)
    hit = (tfar >= jnp.maximum(tnear, 0.0)) & (tnear > 1e-4)
    return jnp.where(hit, tnear, jnp.inf), jnp.argmax(tn, -1)


def _disc_hits(o, d, radius, w0, w1):
    """An upright round top about the local w axis between w0 and w1 (N,): t (inf if no hit) and the axis (2 for its
    flat faces, 0 for its rim)."""
    a = jnp.maximum(d[:, 0] ** 2 + d[:, 1] ** 2, 1e-12)
    b = o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1]
    disc = b * b - a * (o[:, 0] ** 2 + o[:, 1] ** 2 - radius ** 2)
    root = jnp.sqrt(jnp.maximum(disc, 0.0))
    r0, r1 = (-b - root) / a, (-b + root) / a
    dw = jnp.where(jnp.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
    ta, tb = (w0 - o[:, 2]) / dw, (w1 - o[:, 2]) / dw
    f0, f1 = jnp.minimum(ta, tb), jnp.maximum(ta, tb)
    near, far = jnp.maximum(r0, f0), jnp.minimum(r1, f1)
    hit = (disc > 0) & (far >= jnp.maximum(near, 0.0)) & (near > 1e-4)
    return jnp.where(hit, near, jnp.inf), jnp.where(f0 > r0, 2, 0)


def _wall_panels(col, along, z, wall_id, dom):
    """Panels on the walls (Domain.panel_*): the last panel that contains the point wins. Windows get a light
    mullion down the middle, curtains vertical folds, posters / TVs a flat colour."""
    rect = dom.panel_rect[wall_id]                                       # (N, P, 4)
    inside = (along[:, None] >= rect[..., 0]) & (along[:, None] <= rect[..., 1]) & \
             (z[:, None] >= rect[..., 2]) & (z[:, None] <= rect[..., 3])
    P = rect.shape[1]
    j = P - 1 - jnp.argmax(inside[:, ::-1], 1)
    r = jnp.take_along_axis(rect, j[:, None, None], 1)[:, 0]
    rgb = dom.panel_rgb[wall_id, j]
    kind = dom.panel_kind[wall_id, j]
    mullion = jnp.abs(along - 0.5 * (r[:, 0] + r[:, 1])) < 0.025
    folds = 0.82 + 0.18 * jnp.cos(2 * jnp.pi * (along - r[:, 0]) / 0.14)
    f = jnp.where(kind == 0, jnp.where(mullion, 2.5, 1.0), jnp.where(kind == 1, folds, 1.0))
    return jnp.where(jnp.any(inside, 1)[:, None], jnp.clip(rgb * f[:, None], 0.0, 1.0), col)


# walls whose image u axis (left to right, seen from inside the room) runs against the along coordinate
_DECAL_FLIP = jnp.array([False, True, True, False])


def _wall_decals(col, along, z, wall_id, dom, images):
    """Image decals (Domain.decal_*, texels from Env.wall_images): nearest texel, the last decal wins."""
    tex, hw = images
    r = dom.decal_rect                                                   # (D, 4)
    inside = (wall_id[:, None] == dom.decal_wall[None]) & (along[:, None] >= r[:, 0]) & (along[:, None] <= r[:, 1]) & \
             (z[:, None] >= r[:, 2]) & (z[:, None] <= r[:, 3])          # (N, D)
    fu = (along[:, None] - r[:, 0]) / (r[:, 1] - r[:, 0])
    fu = jnp.where(_DECAL_FLIP[dom.decal_wall][None], 1.0 - fu, fu)
    fv = (z[:, None] - r[:, 2]) / (r[:, 3] - r[:, 2])
    cu = jnp.clip(jnp.floor(fu * hw[:, 1]).astype(jnp.int32), 0, hw[:, 1] - 1)
    cv = jnp.clip(jnp.floor(fv * hw[:, 0]).astype(jnp.int32), 0, hw[:, 0] - 1)
    j = r.shape[0] - 1 - jnp.argmax(inside[:, ::-1], 1)
    pick = lambda a: jnp.take_along_axis(a, j[:, None], 1)[:, 0]          # noqa: E731
    texel = tex[j, pick(cv), pick(cu)]
    return jnp.where(jnp.any(inside, 1)[:, None], texel, col)


def _clutter_hits(o, d, crs):
    """Nearest hit on the clutter boxes (world AABBs): t (N,) (inf if none), colour (N, 3) with the gates' face
    shading (1 on x faces, 0.75 on z faces, 0.6 on y faces)."""
    t, ax = _box_hits(jnp.broadcast_to(o, d.shape), d, crs.clutter[:, 0], crs.clutter[:, 1])      # (N, K)
    j = jnp.argmin(t, 1)
    a = jnp.take_along_axis(ax, j[:, None], 1)[:, 0]
    shade = jnp.where(a == 0, 1.0, jnp.where(a == 2, 0.75, 0.6))
    return jnp.min(t, 1), crs.clutter_rgb[j] * shade[:, None]


@jax.jit
def render_rays(xy, pos, quat, dom, crs, boxes, room, light=1.0, images=None, bg=None):
    """Colours (N, 3) in [0, 1] (linear, before exposure effects) for normalised camera coordinates xy, and the
    depth along each ray. Clutter boxes (crs.clutter), wall panels (dom.panel_*) and, with images = Env.wall_images,
    image decals (dom.decal_*) are drawn when present; without them the image is as it was before they existed.
    With bg (background.Background, in the first gate's frame) the room's walls, floor and ceiling are replaced by
    the baked background, and the gates, table and clutter are drawn over it where they are nearer."""
    R = V.quat_to_rot(quat)
    Rcb = _cam_rot_body(dom)
    o = pos + R @ (dom.cam_pos - dom.vp.com)
    dc = jnp.concatenate([xy / dom.fov_scale, jnp.ones((xy.shape[0], 1))], 1)
    dc = dc / jnp.linalg.norm(dc, axis=1, keepdims=True)
    d = dc @ (R @ Rcb).T
    t_room, ax = _room_hit(o, d, room)
    p = o + t_room[:, None] * d
    # room texture
    sgn = jnp.take_along_axis(d, ax[:, None], 1)[:, 0] > 0
    floor = (ax == 2) & sgn
    ceil = (ax == 2) & ~sgn
    wall_id = jnp.where(ax == 0, jnp.where(sgn, 0, 2), jnp.where(sgn, 1, 3))
    along = jnp.where(ax == 0, p[:, 1], p[:, 0])
    stripe = (jnp.mod(along, 0.8) < 0.08)
    base = p[:, 2] > -0.10
    band = jnp.abs(p[:, 2] + 1.25) < 0.04
    wall = dom.wall_rgb[wall_id] * jnp.where(stripe | band, 0.6, 1.0)[:, None]
    wall = jnp.where(base[:, None], jnp.array([0.2, 0.2, 0.22]), wall)
    if getattr(dom, "panel_rect", None) is not None and dom.panel_rect.shape[1] > 0:
        wall = _wall_panels(wall, along, p[:, 2], wall_id, dom)
    if images is not None and getattr(dom, "decal_rect", None) is not None and dom.decal_rect.shape[0] > 0:
        wall = _wall_decals(wall, along, p[:, 2], wall_id, dom, images)
    chk = (jnp.floor(p[:, 0] / 0.5) + jnp.floor(p[:, 1] / 0.5)).astype(jnp.int32) % 2 == 0
    # planks: 0.15 m wide along x, 0.9 m long with the joints staggered from plank to plank, two tones
    plank = jnp.floor(p[:, 1] / 0.15)
    seg = jnp.floor(p[:, 0] / 0.9 + 0.37 * plank)
    tone = jnp.mod(plank * 7 + seg * 3, 2) == 0
    joint = (jnp.mod(p[:, 1], 0.15) < 0.006) | (jnp.mod(p[:, 0] / 0.9 + 0.37 * plank, 1.0) < 0.007)
    pl = jnp.where(tone[:, None], dom.floor_rgb[0], dom.floor_rgb[1]) * jnp.where(joint, 0.8, 1.0)[:, None]
    fl = jnp.where(dom.floor_planks > 0.5, pl, jnp.where(chk[:, None], dom.floor_rgb[0], dom.floor_rgb[1]))
    panel = (jnp.mod(p[:, 0], 1.2) < 0.5) & (jnp.mod(p[:, 1], 1.2) < 0.5)
    ce = dom.ceil_rgb * jnp.where(panel, 1.15, 1.0)[:, None]
    col = jnp.where(floor[:, None], fl, jnp.where(ceil[:, None], ce, wall))
    shade = jnp.where(floor, 1.0, jnp.where(ceil, 0.75, 0.85))
    col = col * shade[:, None]
    if bg is not None:
        Rg0 = C.gate_rot(crs.yaw[0])
        bcol, bt = BG.lookup(bg, jnp.broadcast_to((o - crs.pos[0]) @ Rg0, d.shape), d @ Rg0,
                           getattr(dom, "bg_index", 0))
        on = getattr(dom, "use_bg", 1.0) > 0.5
        col = jnp.where(on, bcol, col)
        t_room = jnp.where(on, bt, t_room)
    # gates
    used = jnp.arange(crs.pos.shape[0]) < crs.num
    stand = getattr(crs, "stand", None)
    if stand is not None:
        leg, thick = boxes[5, 1, 0] - boxes[5, 0, 0], boxes[4, 1, 2] - boxes[4, 0, 2]
        boxes = C.stand_boxes(boxes, stand, boxes[4, 0, 2], thick, leg)

    def per_gate(gp, gy):
        Rg = C.gate_rot(gy)
        bx = C.boxes_for(boxes, gp[2])
        ol, dl = jnp.broadcast_to((o - gp) @ Rg, d.shape), d @ Rg
        t, axis = _box_hits(ol, dl, bx[:, 0], bx[:, 1])
        if stand is not None:                                  # a round top instead of the box around it
            tr, ar = _disc_hits(ol, dl, stand[1], bx[4, 0, 2], bx[4, 1, 2])
            t = t.at[:, 4].set(jnp.where(stand[0] > 0.5, tr, t[:, 4]))
            axis = axis.at[:, 4].set(jnp.where(stand[0] > 0.5, ar, axis[:, 4]))
        return t, axis
    tg, axg = jax.vmap(per_gate)(crs.pos, crs.yaw)           # (G, N, B)
    tg = jnp.where(used[:, None, None], tg, jnp.inf)
    tg = jnp.transpose(tg, (1, 0, 2)).reshape(d.shape[0], -1)
    axg = jnp.transpose(axg, (1, 0, 2)).reshape(d.shape[0], -1)
    j = jnp.argmin(tg, 1)
    t_gate = jnp.min(tg, 1)
    kind = jnp.asarray(C.box_kinds(boxes.shape[0]))[j % boxes.shape[0]]
    gax = jnp.take_along_axis(axg, j[:, None], 1)[:, 0]
    gshade = jnp.where(gax == 0, 1.0, jnp.where(gax == 2, 0.75, 0.6))
    gcol = jnp.stack([dom.gate_rgb, dom.post_rgb, dom.table_rgb])[kind] * gshade[:, None]
    hit_gate = t_gate < t_room
    col = jnp.where(hit_gate[:, None], gcol, col)
    depth = jnp.where(hit_gate, t_gate, t_room)
    if getattr(crs, "clutter", None) is not None and crs.clutter.shape[0] > 0:
        t_cl, ccol = _clutter_hits(o, d, crs)
        hit_cl = t_cl < depth
        col = jnp.where(hit_cl[:, None], ccol, col)
        depth = jnp.where(hit_cl, t_cl, depth)
    return jnp.clip(col * dom.wb * light, 0.0, 1.0), depth


def _cam_rot_body(dom):
    cp, sp = jnp.cos(dom.cam_pitch), jnp.sin(dom.cam_pitch)
    fwd = jnp.array([cp, 0.0, -sp])
    right0 = jnp.array([0.0, 1.0, 0.0])
    down0 = jnp.cross(fwd, right0)
    cr, sr = jnp.cos(dom.cam_roll), jnp.sin(dom.cam_roll)
    right = cr * right0 + sr * down0
    down = jnp.cross(fwd, right)
    return jnp.stack([right, down, fwd], axis=1)


@functools.partial(jax.jit, static_argnums=(1, 2, 3))
def render_image(xy, w, h, ss, pos, quat, dom, crs, boxes, room, images=None, bg=None):
    col, _ = render_rays(xy, pos, quat, dom, crs, boxes, room, images=images, bg=bg)
    return col.reshape(h, w, ss * ss, 3).mean(2)


# ------------------------------------------------------------------------------------------ degradation
@jax.jit
def surrogate(img_a, img_b, dom, key):
    """Training-time degradation at policy resolution. img_a: capture pose, img_b: exposure start pose."""
    img = 0.5 * (img_a + img_b)
    img = (img * dom.brightness - 0.5) * dom.contrast + 0.5
    img = img + dom.noise_std * jax.random.normal(key, img.shape)
    return jnp.round(jnp.clip(img, 0.0, 1.0) * 255.0) / 255.0


def true_pipeline(vga_subframes, brightness, contrast, noise_std, out_wh, quality=75, rng=None):
    """Evaluation-time degradation. vga_subframes: (M, 480, 640, 3) float renders across the exposure.
    Returns (degraded policy-size image float [0,1], the decoded VGA JPEG uint8, jpeg byte size)."""
    rng = np.random.default_rng(0) if rng is None else rng
    img = np.asarray(vga_subframes).mean(0)
    img = (img * brightness - 0.5) * contrast + 0.5
    img = img + noise_std * rng.standard_normal(img.shape)
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    small = cv2.resize(dec, out_wh, interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0, dec, len(buf)
