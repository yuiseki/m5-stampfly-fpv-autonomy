"""Gate courses: square gates on a single post, placed in a room. World NED, origin on the floor at the room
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


def gate_boxes(cfg_course):
    """Gate-local AABBs (min, max), shape (5, 2, 3): top, bottom, left and right bars, and the post to the floor.
    The post's lower end is set per gate from its height (see boxes_for)."""
    h = cfg_course["gate_inner"] / 2
    b = cfg_course["gate_border"]
    d = cfg_course["gate_depth"] / 2
    o = h + b
    return jnp.array([
        [[-d, -o, -o], [d, o, -h]],       # top (w negative = up)
        [[-d, -o, h], [d, o, o]],         # bottom
        [[-d, -o, -h], [d, -h, h]],       # left
        [[-d, h, -h], [d, o, h]],         # right
        [[-d, -0.015, o], [d, 0.015, 9.0]],   # post: lower end replaced by the floor in boxes_for
    ])


def boxes_for(boxes, gate_z):
    """Per-gate boxes with the post ending on the floor (world z = 0 -> local w = -gate_z)."""
    return boxes.at[4, 1, 2].set(-gate_z)


def sample(key, cc, randomize=False, rc=None):
    """Sample a course. cc: cfg['course']; rc: cfg['randomize'] (gate jitter when randomize)."""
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
    margin = 0.6
    lim = room[:2] / 2 - margin
    xy = jnp.clip(xy - centre, -lim, lim)
    start_xy = jnp.clip(start_xy - centre, -lim, lim)
    gz = -jnp.full((MAX_GATES,), cc["gate_height"]) + (u(k[6], -0.15, 0.15, (MAX_GATES,)) if randomize else 0.0)
    pos = jnp.concatenate([xy, gz[:, None]], 1)
    sh = -u(k[7], cc["start_height"][0], cc["start_height"][1])
    syaw = jnp.arctan2(xy[0, 1] - start_xy[1], xy[0, 0] - start_xy[0]) + \
        u(jax.random.fold_in(key, 99), -1.0, 1.0) * jnp.radians(cc["start_yaw_deg"])
    return Course(pos, yaws, jnp.asarray(n), jnp.concatenate([start_xy, sh[None]]), syaw)
