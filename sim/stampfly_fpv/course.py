"""Gate courses: square gates on a single post or on a side table, placed in a room. World NED, origin on the floor at the room
centre. A gate's yaw is the direction it must be flown through (its normal, ccw from +x seen from above in NED,
i.e. the usual NED heading)."""
from pathlib import Path
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

MAX_GATES = 4


@struct.dataclass
class Course:
    pos: jnp.ndarray       # (MAX_GATES, 3) gate centres
    yaw: jnp.ndarray       # (MAX_GATES,)
    num: jnp.ndarray       # number of gates in use
    start_pos: jnp.ndarray
    start_yaw: jnp.ndarray
    # room clutter (sample_clutter): world AABBs standing on the floor, (K, 2, 3) min / max, and their colours (K, 3).
    # K = cc['clutter_boxes'] (default 0: shape (0, 2, 3)); a box left out is empty and far outside the room.
    # None (a Course built without them) is the same as K = 0.
    clutter: Optional[jnp.ndarray] = None
    clutter_rgb: Optional[jnp.ndarray] = None
    # the stand of every gate when course.table has a shape: [round (1 or 0), front, back, side, height,
    # open side] (see stand_dims);
    # None: the stand is the one in the fixed boxes of gate_boxes
    stand: Optional[jnp.ndarray] = None


def gate_rot(yaw):
    """Gate-local (u along the normal, v to the right, w down) -> world."""
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


FLOOR = 9.0        # a box whose lower end (max w) is this reaches down to the floor (see boxes_for)


def gate_boxes(cfg_course):
    """Gate-local AABBs (min, max) with u along the normal, v to the right, w down, origin at the opening's centre.
    The first four are the frame's top, bottom, left and right bars. Then the stand:
      gate_stand "post" (default): one post to the floor, shape (5, 2, 3).
      gate_stand "table": the frame stands on a side table (cfg_course["table"]: square top of side `top`, height
          `height` to the top surface, `thickness`, and two square legs of side `leg` at the corners of one side,
          v < 0, as on a C-shaped sofa table), shape (7, 2, 3): top, then the two legs.
          With a `shape` ("round" or "square") in cfg_course["table"] instead of `top`: stand_dims, on four legs,
          shape (9, 2, 3). These boxes are then those of the nominal stand; stand_boxes puts in an episode's own. The
          top of a round one is the box around it: Env._collides and render.render_rays round it.
    The ends that reach the floor are set per gate from its height in boxes_for."""
    h = cfg_course["gate_inner"] / 2
    b = cfg_course["gate_border"]
    d = cfg_course["gate_depth"] / 2
    o = h + b
    bars = [
        [[-d, -o, -o], [d, o, -h]],       # top (w negative = up)
        [[-d, -o, h], [d, o, o]],         # bottom
        [[-d, -o, -h], [d, -h, h]],       # left
        [[-d, h, -h], [d, o, h]],         # right
    ]
    stand = cfg_course.get("gate_stand", "post")
    if stand == "post":
        return jnp.array(bars + [[[-d, -0.015, o], [d, 0.015, FLOOR]]])
    if stand == "table":
        t = cfg_course["table"]
        if "shape" in t:
            fixed = jnp.concatenate([jnp.array(bars), jnp.zeros((5, 2, 3))])
            return stand_boxes(fixed, stand_dims(cfg_course), o, t["thickness"], t["leg"])
        s, th, lg = t["top"] / 2, t["thickness"], t["leg"]
        return jnp.array(bars + [
            [[-s, -s, o], [s, s, o + th]],                       # the top, its upper surface under the frame
            [[-s, -s, o + th], [-s + lg, -s + lg, FLOOR]],       # legs on the v < 0 side
            [[s - lg, -s, o + th], [s, -s + lg, FLOOR]],
        ])
    raise ValueError(f"unknown gate_stand {stand!r}")


OPEN_SIDES = ("none", "front", "back", "left", "right")


def stand_dims(cc):
    """course.table with a shape -> [round, front, back, side, height, open side] [m]: from the gate's plane to the edge
    in front of it and behind it, and from its middle to the sides; open side: index in OPEN_SIDES of the side without
    legs. None without a shape."""
    t = cc.get("table") or {}
    if cc.get("gate_stand") != "table" or "shape" not in t:
        return None
    if t["shape"] not in ("round", "square"):
        raise ValueError(f"unknown table shape {t['shape']!r}")
    if t["shape"] == "round" and not t["front"] == t["back"] == t["side"]:
        raise ValueError("a round table has front = back = side = its radius")
    return jnp.array([float(t["shape"] == "round"), t["front"], t["back"], t["side"], t["height"],
                      OPEN_SIDES.index(t.get("open_side", "none"))], jnp.float32)


def stand_boxes(boxes, stand, below, thickness, leg):
    """boxes (9, 2, 3) with the top and the four legs of `stand` (stand_dims), its surface at w = below."""
    rnd, f, b, s = stand[0], stand[1], stand[2], stand[3]
    top = jnp.array([[-f, -s, below], [b, s, below + thickness]])
    # a round stool's legs stand inside its rim
    k = jnp.where(rnd > 0.5, 0.7, 1.0)
    legs = [jnp.array([[u0, v0, below + thickness], [u0 + leg, v0 + leg, FLOOR]])
            for u0 in (-k * f, k * b - leg) for v0 in (-k * s, k * s - leg)]
    legs = jnp.stack(legs)                               # front left, front right, back left, back right
    gone = jnp.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]], bool)[stand[5].astype(jnp.int32)]
    legs = jnp.where(gone[:, None, None], CLUTTER_OFF, legs)
    return boxes.at[4:].set(jnp.concatenate([top[None], legs]))


def sample_stand(key, sc):
    """A stand from randomize.stand: a round stool with probability round_prob, otherwise a table."""
    k = jax.random.split(key, 8)
    u = lambda i, r: jax.random.uniform(k[i], (), minval=r[0], maxval=r[1])      # noqa: E731
    rnd = jax.random.bernoulli(k[0], sc["round_prob"])
    r = u(1, sc["radius"])
    size = jnp.where(rnd, jnp.stack([r, r, r]), jnp.stack([u(2, sc["front"]), u(3, sc["back"]), u(4, sc["side"])]))
    c = jax.random.bernoulli(k[6], sc["c_shaped_prob"]) & ~rnd
    side = jnp.where(c, jax.random.randint(k[7], (), 1, len(OPEN_SIDES)), 0)
    return jnp.concatenate([rnd[None].astype(jnp.float32), size, jnp.stack([u(5, sc["height"]), side.astype(jnp.float32)])])


def episode_boxes(boxes, cc, stand):
    """The gate-local boxes of an episode: gate_boxes(cc) with the episode's stand (Course.stand)."""
    if stand is None:
        return boxes
    t = cc["table"]
    return stand_boxes(boxes, stand, boxes[1, 1, 2], t["thickness"], t["leg"])


def gate_centre_height(cc):
    """Height of the opening's centre above the floor [m]: course.gate_height, except on a table, where the frame
    stands on the top and the centre follows from the table's height and the frame's size."""
    if cc.get("gate_stand", "post") == "table":
        return cc["table"]["height"] + cc["gate_inner"] / 2 + cc["gate_border"]
    return cc["gate_height"]


def box_kinds(n_boxes):
    """Surface of each box by index (the layouts of gate_boxes): 0 frame, 1 post or leg (metal), 2 table top."""
    return {5: (0, 0, 0, 0, 1), 7: (0, 0, 0, 0, 2, 1, 1), 9: (0, 0, 0, 0, 2, 1, 1, 1, 1)}[n_boxes]


def boxes_for(boxes, gate_z):
    """Per-gate boxes with the floor-reaching ends set to the floor (world z = 0 -> local w = -gate_z)."""
    return boxes.at[:, 1, 2].set(jnp.where(boxes[:, 1, 2] >= FLOOR, -gate_z, boxes[:, 1, 2]))


CLUTTER_OFF = 1e3      # a clutter box left out: min = max = this point (no hits, no collisions)
# colours of the clutter boxes (furniture, appliances, cushions), sRGB as the other surface colours
CLUTTER_PALETTE = np.array([
    [0.45, 0.31, 0.19], [0.62, 0.46, 0.30], [0.30, 0.20, 0.13],      # mid, light and dark wood
    [0.88, 0.88, 0.86], [0.80, 0.78, 0.72],                          # white, off-white
    [0.55, 0.55, 0.56], [0.38, 0.38, 0.40],                          # greys
    [0.92, 0.40, 0.60], [0.80, 0.14, 0.18],                          # saturated pink, red
    [0.10, 0.10, 0.11], [0.22, 0.22, 0.24],                          # black, dark grey
], np.float32)


def _point_rect_dist(p, lo, hi):
    return jnp.linalg.norm(jnp.maximum(jnp.maximum(lo - p, 0.0), p - hi), axis=-1)


def _segment_rect_dist(a, b, lo, hi):
    """Distance between the segments a -> b (S, 2) and the rectangle [lo, hi] (2,), 0 if they meet."""
    d = b - a
    dd = jnp.where(jnp.abs(d) < 1e-9, 1e-9, d)
    t1, t2 = (lo - a) / dd, (hi - a) / dd
    tn = jnp.max(jnp.minimum(t1, t2), -1)
    tf = jnp.min(jnp.maximum(t1, t2), -1)
    meet = (tn <= tf) & (tf >= 0.0) & (tn <= 1.0)
    corners = jnp.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])     # (4, 2)
    t = (jnp.einsum("ck,sk->sc", corners, d) - jnp.sum(a * d, -1)[:, None]) / jnp.maximum(jnp.sum(d * d, -1), 1e-12)[:, None]
    t = jnp.clip(t, 0.0, 1.0)
    closest = a[:, None] + t[..., None] * d[:, None]                                          # (S, 4, 2)
    dc = jnp.min(jnp.linalg.norm(corners[None] - closest, axis=-1), -1)
    de = jnp.minimum(_point_rect_dist(a, lo, hi), _point_rect_dist(b, lo, hi))
    return jnp.where(meet, 0.0, jnp.minimum(dc, de))


def stand_radius(cc):
    """Horizontal radius of a gate's stand (post or table) about the gate centre."""
    with jax.ensure_compile_time_eval():          # a constant of the configuration, also when called under jit
        st = np.asarray(gate_boxes(cc))[4:, :, :2]
    return float(np.max(np.linalg.norm(np.abs(st).max(1), axis=-1)))


def sample_clutter(key, cc, xy, yaws, n, start_xy):
    """cc['clutter_boxes'] boxes on the floor of the room (course.clutter, course.clutter_rgb): footprint 0.2 to
    1.2 m a side, 0.3 to 1.8 m high, inside the room, with random colours from CLUTTER_PALETTE (+-15 % per channel).
    A box must keep cc['clutter_keep_out'] (horizontally) from the flight corridor (start -> gate 0 -> ... -> the
    last gate in use -> 1.2 m past it along its normal) and 0.3 m from each gate's stand; up to cc['clutter_tries']
    candidates are drawn per box and the first one that fits is kept, otherwise the box is left out (empty, at
    CLUTTER_OFF)."""
    K = int(cc.get("clutter_boxes", 0))
    if K == 0:
        return jnp.zeros((0, 2, 3), jnp.float32), jnp.zeros((0, 3), jnp.float32)
    T = int(cc.get("clutter_tries", 4))
    keep = float(cc.get("clutter_keep_out", 0.5))
    clear = 0.3 + stand_radius(cc)
    room = jnp.asarray(cc["room"], jnp.float32)
    G = xy.shape[0]
    used = jnp.arange(G) < n
    last = xy[n - 1]
    pts = jnp.concatenate([start_xy[None], jnp.where(used[:, None], xy, last),
                           (last + 1.2 * jnp.array([jnp.cos(yaws[n - 1]), jnp.sin(yaws[n - 1])]))[None]])
    k = jax.random.split(key, 5)
    u = lambda kk, lo, hi, shape: jax.random.uniform(kk, shape, minval=lo, maxval=hi)  # noqa: E731
    size = u(k[0], 0.2, 1.2, (K, T, 2))
    height = u(k[1], 0.3, 1.8, (K, T))
    half = jnp.minimum(size, room[:2]) / 2
    centre = (u(k[2], -1.0, 1.0, (K, T, 2))) * (room[:2] / 2 - half)
    lo, hi = centre - half, centre + half

    def fits(lo, hi):
        corridor = jnp.min(_segment_rect_dist(pts[:-1], pts[1:], lo, hi)) >= keep
        gates = jnp.all((_point_rect_dist(xy, lo, hi) >= clear) | ~used)
        return corridor & gates
    ok = jax.vmap(jax.vmap(fits))(lo, hi)                                    # (K, T)
    first = jnp.argmax(ok, 1)
    take = lambda a: jnp.take_along_axis(a, first.reshape((K, 1) + (1,) * (a.ndim - 2)), 1)[:, 0]  # noqa: E731
    lo, hi, height, on = take(lo), take(hi), take(height), jnp.any(ok, 1)
    box = jnp.stack([jnp.concatenate([lo, -height[:, None]], 1), jnp.concatenate([hi, jnp.zeros((K, 1))], 1)], 1)
    box = jnp.where(on[:, None, None], box, CLUTTER_OFF)
    pal = jnp.asarray(CLUTTER_PALETTE)
    rgb = pal[jax.random.randint(k[3], (K,), 0, pal.shape[0])] * u(k[4], 0.85, 1.15, (K, 3))
    return box.astype(jnp.float32), jnp.clip(rgb, 0.0, 1.0).astype(jnp.float32)


def load_track(path, scale=1.0, element=0):
    """Gates of an FPVTrackside track file (FPVTracksideCore DB/JSON/Track.cs, MIT): a JSON list of tracks (or one
    track) with TrackElements, each {ElementType, X, Y, Z, Rotation [deg about up], Scale, ScaleY, Decorative, ...} in
    XNA axes (Y up). Only non-decorative Gate elements (ElementType 1) are kept, in file order, as a closed loop.
    Returns (n, 3) gate centres in NED (x = X, y = Z, z = -Y; the centre is the element's flight point (0, 1, 0) times
    its height scale, as in RaceLib TrackElement.GetLocalFlightPath) and (n,) yaws: the element's local Z axis turned
    by Rotation, flipped where needed to point the way the loop is flown (from the previous gate to the next).
    `scale` multiplies all distances (metres per track unit), for example to shrink a full-size track to a room."""
    import json
    d = json.loads(Path(path).read_text())
    t = d[element] if isinstance(d, list) else d
    pos, nrm = [], []
    for e in t["TrackElements"]:
        if e.get("ElementType") not in (1, "Gate") or e.get("Decorative", False):
            continue
        sy = e.get("ScaleY") or e.get("Scale", 1.0)
        th = np.radians(e.get("Rotation", 0.0))
        pos.append([e["X"], e["Z"], -(e["Y"] + sy)])
        nrm.append([np.sin(th), np.cos(th)])        # local Z (0, 0, 1) turned about up -> (sin, ., cos) -> NED (x, y)
    pos = np.asarray(pos, float) * scale
    nrm = np.asarray(nrm, float)
    n = len(pos)
    if n == 0:
        raise ValueError(f"no gates in {path}")
    travel = np.roll(pos, -1, 0)[:, :2] - np.roll(pos, 1, 0)[:, :2] if n > 1 else nrm
    nrm = np.where((np.sum(nrm * travel, 1) < 0)[:, None], -nrm, nrm)
    return pos.astype(np.float32), np.arctan2(nrm[:, 1], nrm[:, 0]).astype(np.float32)


def sample_track(key, cc, randomize=False, rc=None):
    """The course of cc['track'] (load_track; Env puts the gates in cc['_track_pos'] / cc['_track_yaw']), flown as a
    circuit. The start is start_distance in front of gate 0 along its normal (start_lateral, start_height,
    start_yaw_deg as for the other courses); with randomize the gates move by gate_offset / gate_yaw_deg."""
    rc = rc or {}
    k = jax.random.split(key, 8)
    u = lambda kk, lo, hi, shape=(): jax.random.uniform(kk, shape, minval=lo, maxval=hi)  # noqa: E731
    pos = jnp.asarray(cc["_track_pos"], jnp.float32)
    yaws = jnp.asarray(cc["_track_yaw"], jnp.float32)
    n = pos.shape[0]
    if randomize:
        jx, jy = rc.get("gate_offset", 0.0), jnp.radians(rc.get("gate_yaw_deg", 0.0))
        pos = pos.at[:, :2].add(u(k[0], -jx, jx, (n, 2)))
        yaws = yaws + u(k[1], -jy, jy, (n,))
    nrm = jnp.stack([jnp.cos(yaws[0]), jnp.sin(yaws[0])])
    side = jnp.stack([-nrm[1], nrm[0]])
    d = u(k[2], cc["start_distance"][0], cc["start_distance"][1])
    start_xy = pos[0, :2] - d * nrm + side * u(k[3], -cc["start_lateral"], cc["start_lateral"])
    sh = -u(k[4], cc["start_height"][0], cc["start_height"][1])
    syaw = yaws[0] + u(k[5], -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    return Course(pos, yaws, jnp.asarray(n), jnp.concatenate([start_xy, sh[None]]), syaw,
                  jnp.zeros((0, 2, 3), jnp.float32), jnp.zeros((0, 3), jnp.float32))


def sample(key, cc, randomize=False, rc=None):
    """Sample a course. cc: cfg['course']; rc: cfg['randomize'] (gate jitter when randomize)."""
    if cc.get("_track_pos") is not None:
        return sample_track(key, cc, randomize, rc)
    if cc.get("pair"):
        return sample_pair(key, cc, randomize, rc)
    if cc.get("circuit", False):
        return sample_circuit(key, cc, randomize, rc)
    k = jax.random.split(key, 8)
    n = cc["num_gates"]
    if cc.get("random_num_gates", False):        # 1..num_gates per episode (training on a mixture)
        n = jax.random.randint(jax.random.fold_in(key, 7), (), 1, n + 1)
    room = jnp.asarray(cc["room"], jnp.float32)
    u = lambda kk, lo, hi, shape=(): jax.random.uniform(kk, shape, minval=lo, maxval=hi)  # noqa: E731
    jit_xy = rc["gate_offset"] if randomize else 0.0
    jit_yaw = jnp.radians(rc["gate_yaw_deg"]) if randomize else 0.0
    turn = jnp.radians(cc["gate_turn_deg"])
    # chain of gates from the first one, heading +x with random turns
    yaws = jnp.concatenate([u(k[0], -jit_yaw, jit_yaw, (1,)),
                            u(k[1], -turn, turn, (MAX_GATES - 1,))])
    yaws = jnp.cumsum(yaws)
    spacing = u(k[2], cc["gate_spacing"][0], cc["gate_spacing"][1], (MAX_GATES,))
    step = jnp.stack([jnp.cos(yaws), jnp.sin(yaws)], 1) * spacing[:, None]
    xy = jnp.cumsum(jnp.concatenate([jnp.zeros((1, 2)), step[1:]]), 0)
    xy = xy + u(k[3], -jit_xy, jit_xy, (MAX_GATES, 2))
    # centre the used gates and the start in the room
    d = u(k[4], cc["start_distance"][0], cc["start_distance"][1])
    lat = u(k[5], -cc["start_lateral"], cc["start_lateral"])
    n0 = jnp.array([jnp.cos(yaws[0]), jnp.sin(yaws[0])])
    start_xy = xy[0] - d * n0 + lat * jnp.array([-n0[1], n0[0]])
    used = jnp.arange(MAX_GATES) < n
    pts = jnp.concatenate([jnp.where(used[:, None], xy, xy[0]), start_xy[None]])
    centre = 0.5 * (pts.min(0) + pts.max(0))
    if cc.get("gate_at_centre", False):      # the first gate at the room's centre (walls at known distances)
        centre = xy[0]
    margin = cc.get("room_margin", 0.6)       # [m] gates and start at least this far from the walls
    lim = room[:2] / 2 - margin
    xy = jnp.clip(xy - centre, -lim, lim)
    start_xy = jnp.clip(start_xy - centre, -lim, lim)
    stand = stand_dims(cc)
    if stand is not None and randomize and rc.get("stand"):
        stand = sample_stand(jax.random.fold_in(key, 556), rc["stand"])
    centre_h = gate_centre_height(cc) if stand is None else stand[4] + cc["gate_inner"] / 2 + cc["gate_border"]
    gz = -jnp.full((MAX_GATES,), centre_h) + (u(k[6], -1.0, 1.0, (MAX_GATES,)) * cc.get("gate_height_jitter", 0.15) if randomize else 0.0)
    pos = jnp.concatenate([xy, gz[:, None]], 1)
    sh = -u(k[7], cc["start_height"][0], cc["start_height"][1])
    syaw = jnp.arctan2(xy[0, 1] - start_xy[1], xy[0, 0] - start_xy[0]) + \
        u(jax.random.fold_in(key, 99), -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    clutter, clutter_rgb = sample_clutter(jax.random.fold_in(key, 555), cc, xy, yaws, n, start_xy)
    return Course(pos, yaws, jnp.asarray(n), jnp.concatenate([start_xy, sh[None]]), syaw, clutter, clutter_rgb, stand)


def sample_circuit(key, cc, randomize=False, rc=None):
    """A closed loop of cc['num_gates'] gates, flown round and round (cc['laps'] laps): the gates sit on a ring
    whose radius gives the sampled gate spacing, the ring is squashed into an oval by up to cc['circuit_oval'],
    and each gate faces along the loop (from the gate before it to the gate after it). The direction (left or
    right turns) is random. The arrays hold exactly num_gates gates, so the count is not limited by MAX_GATES."""
    k = jax.random.split(key, 10)
    n = int(cc["num_gates"])
    room = jnp.asarray(cc["room"], jnp.float32)
    u = lambda kk, lo, hi, shape=(): jax.random.uniform(kk, shape, minval=lo, maxval=hi)  # noqa: E731
    jit_xy = rc["gate_offset"] if randomize else 0.0
    jit_yaw = jnp.radians(rc["gate_yaw_deg"]) if randomize else 0.0
    spacing = u(k[0], cc["gate_spacing"][0], cc["gate_spacing"][1])
    radius = spacing / (2 * jnp.sin(jnp.pi / n))
    sign = jnp.where(jax.random.bernoulli(k[1]), 1.0, -1.0)
    oval = u(k[2], 0.0, cc.get("circuit_oval", 0.0))
    lim = room[:2] / 2 - 0.6
    radius = jnp.minimum(radius, (jnp.min(lim) - jit_xy) / (1 + oval))    # a smaller loop rather than a clipped one
    phase = u(k[3], 0.0, 2 * jnp.pi)
    th0 = u(k[4], 0.0, 2 * jnp.pi)

    def on_loop(th):          # an ellipse of the same mean radius, turned by `phase`
        e = jnp.stack([(1 + oval) * jnp.cos(th), (1 - oval) * jnp.sin(th)], -1) * radius
        c, s = jnp.cos(phase), jnp.sin(phase)
        return e @ jnp.array([[c, s], [-s, c]])
    th = th0 + sign * 2 * jnp.pi * jnp.arange(n) / n
    xy = on_loop(th)
    along = jnp.roll(xy, -1, 0) - jnp.roll(xy, 1, 0)
    yaws = jnp.arctan2(along[:, 1], along[:, 0]) + u(k[5], -jit_yaw, jit_yaw, (n,))
    # the start: on the loop between the last gate and gate 0, a little more than half a spacing before gate 0
    back = cc.get("circuit_start", 0.55)
    start_xy = on_loop(th0 - sign * back * 2 * jnp.pi / n)
    out = start_xy / (jnp.linalg.norm(start_xy) + 1e-6)
    start_xy = start_xy + out * u(k[6], -cc["start_lateral"], cc["start_lateral"]) * 0.5
    xy = xy + u(k[7], -jit_xy, jit_xy, (n, 2))
    xy = jnp.clip(xy, -lim, lim)
    start_xy = jnp.clip(start_xy, -lim, lim)
    gz = -jnp.full((n,), gate_centre_height(cc)) + (u(k[8], -1.0, 1.0, (n,)) * cc.get("gate_height_jitter", 0.15) if randomize else 0.0)
    sh = -u(k[9], cc["start_height"][0], cc["start_height"][1])
    syaw = jnp.arctan2(xy[0, 1] - start_xy[1], xy[0, 0] - start_xy[0]) + \
        u(jax.random.fold_in(key, 99), -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    return Course(jnp.concatenate([xy, gz[:, None]], 1), yaws, jnp.asarray(n),
                  jnp.concatenate([start_xy, sh[None]]), syaw, jnp.zeros((0, 2, 3), jnp.float32),
                  jnp.zeros((0, 3), jnp.float32))


def sample_pair(key, cc, randomize=False, rc=None):
    """Two gates side by side, flown out through the first and back through the second: a circuit of two. cc['pair']: side (1: the second
    stands to the right of the first, seen flying through it, -1: to the left), apart [m] between their middles, drop [m] of the second
    below the first. The second stands on the stand of cc['table'], the first `drop` higher on the same. The first is at the room's
    centre (course.keep has the walls); with randomize both move by gate_offset / gate_yaw_deg / gate_height_jitter."""
    k = jax.random.split(key, 9)
    u = lambda kk, lo, hi, shape=(): jax.random.uniform(kk, shape, minval=lo, maxval=hi)  # noqa: E731
    p = cc["pair"]
    yaws, xy = jnp.array([0.0, jnp.pi]), jnp.array([[0.0, 0.0], [0.0, p["side"] * p["apart"]]])
    stand = stand_dims(cc)
    if stand is not None and randomize and rc.get("stand"):
        stand = sample_stand(jax.random.fold_in(key, 556), rc["stand"])
    low = gate_centre_height(cc) if stand is None else stand[4] + cc["gate_inner"] / 2 + cc["gate_border"]
    gz = -jnp.array([1.0, 0.0]) * p["drop"] - low
    if randomize:
        jx, jy = rc["gate_offset"], jnp.radians(rc["gate_yaw_deg"])
        xy = xy + u(k[0], -jx, jx, (2, 2))
        yaws = yaws + u(k[1], -jy, jy, (2,))
        gz = gz + u(k[2], -1.0, 1.0, (2,)) * cc.get("gate_height_jitter", 0.15)
    n0 = jnp.array([jnp.cos(yaws[0]), jnp.sin(yaws[0])])
    d = u(k[3], cc["start_distance"][0], cc["start_distance"][1])
    start_xy = xy[0] - d * n0 + u(k[4], -cc["start_lateral"], cc["start_lateral"]) * jnp.array([-n0[1], n0[0]])
    sh = -u(k[5], cc["start_height"][0], cc["start_height"][1])
    syaw = jnp.arctan2(xy[0, 1] - start_xy[1], xy[0, 0] - start_xy[0]) + u(k[6], -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    return Course(jnp.concatenate([xy, gz[:, None]], 1), yaws, jnp.asarray(2), jnp.concatenate([start_xy, sh[None]]), syaw,
                  jnp.zeros((0, 2, 3), jnp.float32), jnp.zeros((0, 3), jnp.float32), stand)
