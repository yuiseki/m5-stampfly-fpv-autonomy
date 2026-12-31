"""The cardboard gate on a side table (configs/setups/cardboard_table.yaml): configuration, geometry, collision,
colours, and that the default setup renders as before."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config, course as C, render as Rn, vehicle as V
from stampfly_fpv.env import Env

SETUP = ["setup=cardboard_table", "course.num_gates=1"]


@pytest.fixture(scope="module")
def cfg():
    return config.load(overrides=SETUP)


@pytest.fixture(scope="module")
def env(cfg):
    return Env(cfg)


def test_setup_is_merged_and_later_overrides_win():
    c = config.load(overrides=["setup=cardboard_table", "course.gate_border=0.07"])
    assert c["course"]["gate_inner"] == pytest.approx(0.40)
    assert c["course"]["gate_stand"] == "table"
    assert c["course"]["gate_border"] == pytest.approx(0.07)
    assert config.load()["course"]["gate_inner"] == pytest.approx(0.60)      # the default is untouched


def test_frame_stands_on_the_table_top(cfg):
    cc = cfg["course"]
    t = cc["table"]
    bx = np.asarray(C.boxes_for(C.gate_boxes(cc), -cc["gate_height"]))
    assert bx.shape == (7, 2, 3)
    frame_bottom = -cc["gate_height"] + bx[1, 1, 2]                 # world z (NED, floor = 0) of the frame's lower edge
    assert frame_bottom == pytest.approx(-t["height"], abs=1e-6)
    top = bx[4]
    assert -cc["gate_height"] + top[0, 2] == pytest.approx(-t["height"], abs=1e-6)
    assert np.allclose(top[1, :2] - top[0, :2], t["top"])
    for leg in bx[5:]:                                                  # the legs reach the floor
        assert -cc["gate_height"] + leg[1, 2] == pytest.approx(0.0, abs=1e-6)


def test_collisions_with_the_table(env):
    s = env.reset(jax.random.PRNGKey(0))
    crs = s.course
    gp, R = np.asarray(crs.pos[0]), np.asarray(C.gate_rot(crs.yaw[0]))
    t = env.cfg["course"]["table"]
    world = lambda u, v, z: np.array([*(gp[:2] + R[:2, :2] @ np.array([u, v])), z])  # noqa: E731
    assert not bool(env._collides(jnp.asarray(gp), crs))                               # the opening's centre
    assert bool(env._collides(jnp.asarray(world(0.0, 0.0, -t["height"] - 0.03)), crs))  # just above the top
    assert bool(env._collides(jnp.asarray(world(0.0, 0.0, -t["height"] + t["thickness"] + 0.04)), crs))  # the top from below
    s0 = t["top"] / 2 - t["leg"] / 2
    assert bool(env._collides(jnp.asarray(world(s0, -s0, -0.25)), crs))                # a leg
    assert not bool(env._collides(jnp.asarray(world(0.0, s0, -0.25)), crs))           # the open side, under the top


def _ray_colour(env, dom, crs, target):
    """Colour of the ray from 1.5 m in front of the gate towards `target` (world), white balance included."""
    gp, R = np.asarray(crs.pos[0]), np.asarray(C.gate_rot(crs.yaw[0]))
    eye = gp - 1.5 * R[:, 0]
    d = target - eye
    d = d / np.linalg.norm(d)
    # a camera that looks along d: body x = d (level camera, no pitch, at the body origin)
    yaw, pitch = np.arctan2(d[1], d[0]), np.arcsin(-d[2])
    quat = V.euler_to_quat(0.0, pitch, yaw)
    dom = dom.replace(cam_pos=dom.vp.com, cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()), fov_scale=jnp.ones(()))
    col, depth = Rn.render_rays(jnp.zeros((1, 2)), jnp.asarray(eye), quat, dom, crs, env.boxes, env.room)
    return np.asarray(col[0]), float(depth[0])


def test_frame_and_table_colours(env):
    s = env.reset(jax.random.PRNGKey(0))
    crs, dom = s.course, s.domain
    gp, R = np.asarray(crs.pos[0]), np.asarray(C.gate_rot(crs.yaw[0]))
    cc = env.cfg["course"]
    bar = gp + R @ np.array([0.0, 0.0, -(cc["gate_inner"] / 2 + cc["gate_border"] / 2)])   # the top bar
    col, depth = _ray_colour(env, dom, crs, bar)
    assert depth == pytest.approx(np.linalg.norm(bar - (gp - 1.5 * R[:, 0])), abs=0.03)
    assert np.allclose(col, np.asarray(cc["gate_rgb"]), atol=1e-4)    # facing the frame: shade 1
    edge = gp + R @ np.array([-cc["table"]["top"] / 2, 0.0, C.gate_centre_height(cc) - cc["table"]["height"] + 0.01])
    col, _ = _ray_colour(env, dom, crs, edge)                           # the table top's front edge
    assert np.allclose(col, np.asarray(cc["table_rgb"]), atol=1e-4)


def test_default_setup_keeps_its_colours():
    e = Env(config.load(overrides=["course.num_gates=1"]))
    d = e.nominal_domain()
    assert np.allclose(d.gate_rgb, [1.0, 0.42, 0.08])
    assert np.allclose(d.wb, 1.0)
    assert float(d.floor_planks) == 0.0
    assert e.boxes.shape == (5, 2, 3)
    er = Env(config.load(overrides=["course.num_gates=1"]), randomize=True)
    dr = er.sample_domain(jax.random.PRNGKey(3))
    assert np.allclose(dr.gate_rgb, [1.0, 0.42, 0.08]) and np.allclose(dr.wb, 1.0)     # no colour jitter by default


def test_colour_randomisation_ranges(cfg):
    e = Env(cfg, randomize=True)
    r = cfg["randomize"]
    doms = jax.jit(jax.vmap(e.sample_domain))(jax.random.split(jax.random.PRNGKey(4), 256))
    g = np.asarray(doms.gate_rgb) / np.asarray(cfg["course"]["gate_rgb"])
    lo, hi = (1 - r["colour_jitter"]) * (1 - r["colour_tint"]), (1 + r["colour_jitter"]) * (1 + r["colour_tint"])
    assert g.min() >= lo - 1e-6 and g.max() <= hi + 1e-6
    tint = g / g.mean(1, keepdims=True)                                 # the channels of a surface move together
    assert np.abs(tint - 1).max() < 2 * r["colour_tint"] + 1e-6
    assert g.std() > 0.05
    wb = np.asarray(doms.wb)
    assert wb.min() >= 1 - r["white_balance"] - 1e-6 and wb.max() <= 1 + r["white_balance"] + 1e-6
    planks = np.asarray(doms.floor_planks)
    assert 0.5 < planks.mean() < 0.95                                  # mostly planks, some checker


# ---------------------------------------------------------------- the 1.2 m room: start close, stop behind the gate
SHORT = ["setup=cardboard_table_short"]


@pytest.fixture(scope="module")
def short_env():
    return Env(config.load(overrides=SHORT))


def test_short_room_walls_are_the_given_distance_from_the_gate():
    cfg = config.load(overrides=SHORT)
    cc = cfg["course"]
    for rnd in (False, True):
        e = Env(cfg, randomize=rnd)
        for i in range(16):
            s = e.reset(jax.random.PRNGKey(i))
            gp, start = np.asarray(s.course.pos[0]), np.asarray(s.course.start_pos)
            assert np.allclose(gp[:2], 0.0, atol=1e-6)                        # the gate at the room's centre
            assert cc["room"][0] / 2 == pytest.approx(1.2)
            R = np.asarray(C.gate_rot(s.course.yaw[0]))
            d = -(R.T @ (start - gp))[0]                                      # start distance in front of the gate
            assert cc["start_distance"][0] - 0.01 <= d <= cc["start_distance"][1] + 0.01
            assert -start[2] >= cc["start_height"][0] - 1e-6


def _put_before_gate(env, s, x, speed):
    Rg = C.gate_rot(s.course.yaw[0])
    return s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([x, 0.0, 0.0]),
                                         vel=Rg @ jnp.array([speed, 0.0, 0.0])))


def test_episode_goes_on_after_the_gate_and_succeeds_after_the_stop_time(short_env):
    env = short_env
    s = _put_before_gate(env, env.reset(jax.random.PRNGKey(1)), -0.004, 0.5)
    hover = env.sticks_to_action(s.prev_action)
    step = jax.jit(env.step)
    s, r, d, info = step(s, hover)
    assert bool(info["passed"]) and not bool(d) and int(s.outcome) == 0
    stop = env.cfg["course"]["stop_time"]
    n = int(round(stop / env.cfg["timing"]["action_period"]))
    for _ in range(n - 2):
        s, r, d, info = step(s, hover)
        assert not bool(d)
    for _ in range(4):
        s, r, d, info = step(s, hover)
    assert bool(d) and int(s.outcome) == 1


def test_hitting_the_back_wall_after_the_gate_is_a_collision(short_env):
    env = short_env
    s = _put_before_gate(env, env.reset(jax.random.PRNGKey(2)), -0.05, 3.0)
    hover = env.sticks_to_action(s.prev_action)
    step = jax.jit(env.step)
    outcome = 0
    for _ in range(40):
        s, r, d, info = step(s, hover)
        if bool(d):
            outcome = int(s.outcome)
            break
    assert outcome == 2


def test_moving_after_the_gate_is_penalised(short_env):
    env = short_env
    s0 = env.reset(jax.random.PRNGKey(3))
    hover = env.sticks_to_action(s0.prev_action)
    s = _put_before_gate(env, s0, -0.004, 0.5)
    s, *_ = env.step(s, hover)                                          # passed
    slow = s.replace(body=s.body.replace(vel=s.body.vel * 0.1))
    _, r_slow, *_ = env.step(slow, hover)
    _, r_fast, *_ = env.step(s, hover)
    assert float(r_fast) < float(r_slow) - 0.05


def test_default_still_ends_on_the_last_gate(env):
    s = _put_before_gate(env, env.reset(jax.random.PRNGKey(1)), -0.004, 0.5)
    s, r, d, info = env.step(s, env.sticks_to_action(s.prev_action))
    assert bool(info["passed"]) and bool(d) and int(s.outcome) == 1


@pytest.mark.parametrize("inner", [0.19, 0.40, 0.60])
def test_the_table_top_is_at_its_height_whatever_the_gate_size(inner):
    """The frame stands on the table: the opening's centre follows from the table's height and the frame's size."""
    cfg = config.load(overrides=SETUP + [f"course.gate_inner={inner}"])
    cc, t = cfg["course"], cfg["course"]["table"]
    assert C.gate_centre_height(cc) == pytest.approx(t["height"] + inner / 2 + cc["gate_border"])
    s = Env(cfg).reset(jax.random.PRNGKey(0))
    gz = float(s.course.pos[0, 2])                                       # world z (NED) of the opening's centre
    assert -gz == pytest.approx(C.gate_centre_height(cc), abs=cc["gate_height_jitter"] + 1e-6)
    bx = np.asarray(C.boxes_for(C.gate_boxes(cc), gz))
    assert gz + bx[4, 0, 2] == pytest.approx(-t["height"], abs=1e-6)     # the top's upper surface
    assert gz + bx[5, 1, 2] == pytest.approx(0.0, abs=1e-6)              # the legs reach the floor


def test_measured_gate_setup():
    """cardboard_table_short_measured: the short room with the gate as built and measured (photogrammetry), the
    opening's centre 0.78 m up, the frame a box 4.8 cm deep."""
    cc = config.load(overrides=["setup=cardboard_table_short_measured"])["course"]
    assert cc["gate_inner"] == pytest.approx(0.41) and cc["gate_border"] == pytest.approx(0.053)
    assert cc["gate_depth"] == pytest.approx(0.048) and cc["table"]["height"] == pytest.approx(0.522)
    assert C.gate_centre_height(cc) == pytest.approx(0.78, abs=0.002)
    assert cc["room"] == config.load(overrides=["setup=cardboard_table_short"])["course"]["room"]
