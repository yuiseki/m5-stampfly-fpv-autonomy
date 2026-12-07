"""Gate courses: square gates on a single post or on a side table, placed in a room. World NED, origin on the floor at the room
centre. A gate's yaw is the direction it must be flown through (its normal, ccw from +x seen from above in NED,
i.e. the usual NED heading)."""
import jax
import jax.numpy as jnp
from flax import struct

MAX_GATES = 4


@struct.dataclass
class Course:
    pos: jnp.ndarray       # (MAX_GATES, 3) gate centres
    yaw: jnp.ndarray       # (MAX_GATES,)
    num: jnp.ndarray       # number of gates in use
    start_pos: jnp.ndarray
    start_yaw: jnp.ndarray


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
        s, th, lg = t["top"] / 2, t["thickness"], t["leg"]
        return jnp.array(bars + [
            [[-s, -s, o], [s, s, o + th]],                       # the top, its upper surface under the frame
            [[-s, -s, o + th], [-s + lg, -s + lg, FLOOR]],       # legs on the v < 0 side
            [[s - lg, -s, o + th], [s, -s + lg, FLOOR]],
        ])
    raise ValueError(f"unknown gate_stand {stand!r}")


def box_kinds(n_boxes):
    """Surface of each box by index (the layouts of gate_boxes): 0 frame, 1 post or leg (metal), 2 table top."""
    return {5: (0, 0, 0, 0, 1), 7: (0, 0, 0, 0, 2, 1, 1)}[n_boxes]


def boxes_for(boxes, gate_z):
    """Per-gate boxes with the floor-reaching ends set to the floor (world z = 0 -> local w = -gate_z)."""
    return boxes.at[:, 1, 2].set(jnp.where(boxes[:, 1, 2] >= FLOOR, -gate_z, boxes[:, 1, 2]))


def sample(key, cc, randomize=False, rc=None):
    """Sample a course. cc: cfg['course']; rc: cfg['randomize'] (gate jitter when randomize)."""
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
    gz = -jnp.full((MAX_GATES,), cc["gate_height"]) + (u(k[6], -1.0, 1.0, (MAX_GATES,)) * cc.get("gate_height_jitter", 0.15) if randomize else 0.0)
    pos = jnp.concatenate([xy, gz[:, None]], 1)
    sh = -u(k[7], cc["start_height"][0], cc["start_height"][1])
    syaw = jnp.arctan2(xy[0, 1] - start_xy[1], xy[0, 0] - start_xy[0]) + \
        u(jax.random.fold_in(key, 99), -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    return Course(pos, yaws, jnp.asarray(n), jnp.concatenate([start_xy, sh[None]]), syaw)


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
    gz = -jnp.full((n,), cc["gate_height"]) + (u(k[8], -1.0, 1.0, (n,)) * cc.get("gate_height_jitter", 0.15) if randomize else 0.0)
    sh = -u(k[9], cc["start_height"][0], cc["start_height"][1])
    syaw = jnp.arctan2(xy[0, 1] - start_xy[1], xy[0, 0] - start_xy[0]) + \
        u(jax.random.fold_in(key, 99), -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    return Course(jnp.concatenate([xy, gz[:, None]], 1), yaws, jnp.asarray(n),
                  jnp.concatenate([start_xy, sh[None]]), syaw)
