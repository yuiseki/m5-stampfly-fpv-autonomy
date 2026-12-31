"""Room clutter (course.clutter_boxes), wall panels (course.wall_panels) and wall image decals (course.wall_images):
all off by default, and the default setups reset and render exactly as before they existed."""
import cv2
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config, course as C, render as Rn, vehicle as V
from stampfly_fpv.env import Env

CLUTTER = ["setup=cardboard_table_short_clutter"]
FAR = 1e2                     # a disabled box lies beyond this

# reset(PRNGKey(5)) and a 16 x 12 render of its start view, computed with the code before clutter existed (the
# colours of the setups were measured later, so only their geometry and depths are compared)
BASELINE = {
    ((), False): dict(
        body=[-1.2834348678588867, -0.0566248893737793, -0.9508543610572815],
        gates=[[1.2834348678588867, 0.0566248893737793, -0.8999999761581421], [2.4000000953674316, 0.1445786952972412, -0.8999999761581421],
               [2.4000000953674316, 1.17143714427948, -0.8999999761581421], [2.4000000953674316, 1.899999976158142, -0.8999999761581421]],
        colsum=[107.65400056540966, 97.29340194165707, 86.34240221604705], depthsum=651.8226761817932,
        px=[[0.6449999809265137, 0.6449999809265137, 0.6299999952316284], [0.40800002217292786, 0.38760000467300415, 0.33660003542900085],
            [0.3570000231266022, 0.3774000406265259, 0.40800002217292786], [0.5199999809265137, 0.4000000059604645, 0.2800000011920929]]),
    ((), True): dict(
        body=[-1.2416887283325195, -0.32957640290260315, -0.9508543610572815],
        gates=[[1.2416887283325195, 0.32957640290260315, -0.8496907353401184], [2.4000000953674316, 0.9190086126327515, -1.0086891651153564],
               [2.4000000953674316, 1.899999976158142, -0.9462883472442627], [2.4000000953674316, 1.899999976158142, -0.9568672180175781]],
        colsum=[105.76225097477436, 94.58665220439434, 82.66890242695808], depthsum=621.1319080591202,
        px=[[0.6449999809265137, 0.6449999809265137, 0.6299999952316284], [0.40800002217292786, 0.38760000467300415, 0.33660003542900085],
            [1.0, 0.41999998688697815, 0.07999999821186066], [0.5199999809265137, 0.4000000059604645, 0.2800000011920929]]),
    (("setup=cardboard_table_short",), False): dict(
        body=[-1.0300610065460205, -0.0566248893737793, -0.7657688856124878],
        gates=[[0.0, 0.0, -0.7699999809265137], [1.100000023841858, 0.08795381337404251, -0.7699999809265137],
               [1.100000023841858, 1.1148122549057007, -0.7699999809265137], [1.100000023841858, 1.399999976158142, -0.7699999809265137]],
        colsum=[128.53600274026394, 125.27800127863884, 119.24960044771433], depthsum=393.14212626218796,
        px=[[0.7480000257492065, 0.7480000257492065, 0.7310000061988831], [0.7310000061988831, 0.7310000061988831, 0.7139999866485596],
            [0.4487999975681305, 0.4487999975681305, 0.4386000335216522], [0.7400000095367432, 0.7099999785423279, 0.6600000262260437]]),
    (("setup=cardboard_table_short",), True): dict(
        body=[-0.9941675066947937, -0.2754324674606323, -0.7657688856124878],
        gates=[[0.0, 0.0, -0.7666460275650024], [1.100000023841858, 0.5132610201835632, -0.7772459387779236],
               [1.100000023841858, 1.399999976158142, -0.77308589220047], [1.100000023841858, 1.399999976158142, -0.7737911343574524]],
        colsum=[107.00429308414459, 127.46524855494499, 108.06229108572006], depthsum=378.5126361846924,
        px=[[0.7213189601898193, 0.9089738130569458, 0.7431864142417908], [0.6127896904945374, 0.7237852811813354, 0.627514660358429],
            [0.7213189601898193, 0.9089738130569458, 0.7431864142417908], [0.4983050227165222, 0.5756861567497253, 0.5035749077796936]]),
}


@pytest.mark.parametrize("ov,rnd", list(BASELINE))
def test_default_setups_reset_and_render_as_before(ov, rnd):
    # the pictures were recorded when the centre of mass, from which the camera's place is reckoned, was still a guess
    cfg = config.load(overrides=["vehicle.com_offset=[0.002,0.0,-0.001]", "randomize.com_xy=0.004", *ov])
    e = Env(cfg, randomize=rnd)
    s = e.reset(jax.random.PRNGKey(5))
    b = BASELINE[(ov, rnd)]
    assert s.course.clutter.shape == (0, 2, 3) and s.course.clutter_rgb.shape == (0, 3)
    assert s.domain.panel_rect.shape == (4, 0, 4) and s.domain.decal_rect.shape == (0, 4)
    assert e.wall_images is None
    assert np.allclose(np.asarray(s.body.pos), b["body"], rtol=0, atol=1e-7)
    assert np.allclose(np.asarray(s.course.pos), b["gates"], rtol=0, atol=1e-7)
    xy = Rn.pixel_rays(cfg["camera"], 16, 12)
    col, depth = Rn.render_rays(xy, s.body.pos, s.body.quat, s.domain, s.course, e.boxes, e.room)
    # the same as through the code path of a Course / Domain built without the new fields
    legacy_crs = s.course.replace(clutter=None, clutter_rgb=None)
    legacy_dom = s.domain.replace(panel_rect=None, panel_rgb=None, panel_kind=None, decal_wall=None, decal_rect=None)
    col0, depth0 = Rn.render_rays(xy, s.body.pos, s.body.quat, legacy_dom, legacy_crs, e.boxes, e.room)
    assert np.array_equal(np.asarray(col), np.asarray(col0)) and np.array_equal(np.asarray(depth), np.asarray(depth0))
    col, depth = np.asarray(col, np.float64), np.asarray(depth, np.float64)
    assert depth.sum() == pytest.approx(b["depthsum"], rel=1e-7)
    if not ov:              # the setups' colours are tuned from measurements; default.yaml's are fixed
        assert np.allclose(col.sum(0), b["colsum"], rtol=1e-7, atol=0)
        assert np.allclose(col[[0, 77, 100, 191]], b["px"], rtol=0, atol=1e-7)


def test_circuit_has_no_clutter():
    cfg = config.load(overrides=["course.circuit=true", "course.num_gates=6", "course.room=[9.0,9.0,2.4]"])
    s = Env(cfg).reset(jax.random.PRNGKey(0))
    assert s.course.clutter.shape == (0, 2, 3)


# ---------------------------------------------------------------- clutter boxes
@pytest.fixture(scope="module")
def ccfg():
    return config.load(overrides=CLUTTER)


@pytest.fixture(scope="module")
def cenv(ccfg):
    return Env(ccfg, randomize=True)


@pytest.fixture(scope="module")
def resets(cenv):
    return jax.jit(jax.vmap(cenv.reset))(jax.random.split(jax.random.PRNGKey(11), 64))


def _rect_dist(p, lo, hi):
    return np.linalg.norm(np.maximum(np.maximum(lo - p, 0.0), p - hi), axis=-1)


def _corridor(crs, i, extra=1.2):
    n = int(crs.num[i])
    pts = [np.asarray(crs.start_pos[i, :2])] + [np.asarray(crs.pos[i, g, :2]) for g in range(n)]
    yaw = float(crs.yaw[i, n - 1])
    pts.append(pts[-1] + extra * np.array([np.cos(yaw), np.sin(yaw)]))
    t = np.linspace(0, 1, 400)[:, None]
    return np.concatenate([a + (b - a) * t for a, b in zip(pts[:-1], pts[1:])])


def test_setup_values(ccfg):
    cc = ccfg["course"]
    assert cc["clutter_boxes"] == 8 and cc["wall_panels"] == 3 and cc["clutter_keep_out"] == pytest.approx(0.4)
    assert cc["gate_at_centre"] and cc["room"] == [2.4, 3.0, 2.4]          # inherited from cardboard_table_short


def test_boxes_stay_in_the_room_and_out_of_the_corridor(ccfg, resets):
    cc = ccfg["course"]
    room = np.asarray(cc["room"])
    lo, hi = np.array([-room[0] / 2, -room[1] / 2, -room[2]]), np.array([room[0] / 2, room[1] / 2, 0.0])
    crs = resets.course
    boxes = np.asarray(crs.clutter)
    assert boxes.shape == (64, 8, 2, 3)
    rgb = np.asarray(crs.clutter_rgb)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0
    n_on = 0
    for i in range(64):
        path = _corridor(crs, i)
        for k in range(8):
            bmin, bmax = boxes[i, k]
            if bmin[0] > FAR:
                assert np.allclose(bmin, bmax)                          # disabled: empty
                continue
            n_on += 1
            assert np.all(bmin >= lo - 1e-5) and np.all(bmax <= hi + 1e-5)
            size = bmax - bmin
            assert 0.2 - 1e-5 <= size[0] <= 1.2 + 1e-5 and 0.2 - 1e-5 <= size[1] <= 1.2 + 1e-5
            assert 0.3 - 1e-5 <= size[2] <= 1.8 + 1e-5
            assert bmax[2] == pytest.approx(0.0, abs=1e-6)              # standing on the floor
            d = _rect_dist(path, bmin[:2], bmax[:2]).min()
            assert d >= cc["clutter_keep_out"] - 1e-4
            for g in range(int(crs.num[i])):
                assert _rect_dist(np.asarray(crs.pos[i, g, :2]), bmin[:2], bmax[:2]) >= 0.3 + cc["table"]["top"] / 2
    assert n_on / 64 >= 1.0                                             # some clutter in most rooms


def _enabled(crs):
    return np.where(np.asarray(crs.clutter[:, 0, 0]) < FAR)[0]


def _look(eye, target):
    d = target - eye
    d = d / np.linalg.norm(d)
    return V.euler_to_quat(0.0, np.arcsin(-d[2]), np.arctan2(d[1], d[0]))


def _ray(env, dom, crs, eye, target, images=None):
    dom = dom.replace(cam_pos=dom.vp.com, cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()), fov_scale=jnp.ones(()))
    col, depth = Rn.render_rays(jnp.zeros((1, 2)), jnp.asarray(eye, jnp.float32), _look(eye, target), dom, crs,
                                env.boxes, env.room, images=images)
    return np.asarray(col[0]), float(depth[0])


def _one(resets, i):
    return jax.tree.map(lambda a: a[i], resets)


def test_a_ray_at_a_box_returns_its_colour_and_depth(cenv, resets):
    checked = 0
    for i in range(8):
        s = _one(resets, i)
        for k in _enabled(s.course)[:2]:
            bmin, bmax = np.asarray(s.course.clutter[k])
            rgb = np.asarray(s.course.clutter_rgb[k])
            crs = s.course.replace(clutter=s.course.clutter[k:k + 1], clutter_rgb=s.course.clutter_rgb[k:k + 1],
                                   num=jnp.asarray(0))
            c = 0.5 * (bmin + bmax)
            face = bmax[0] if c[0] < 0 else bmin[0]                     # the face towards the room's centre
            eye = np.array([face + (0.25 if c[0] < 0 else -0.25), c[1], c[2]])
            col, depth = _ray(cenv, s.domain, crs, eye, np.array([face, c[1], c[2]]))
            assert depth == pytest.approx(0.25, abs=1e-4)
            assert np.allclose(col, np.clip(rgb * 1.0 * np.asarray(s.domain.wb), 0, 1), atol=1e-5)
            # from above: the top face, shaded 0.75
            eye = np.array([c[0], c[1], bmin[2] - 0.3])
            col, depth = _ray(cenv, s.domain, crs, eye, np.array([c[0] + 1e-3, c[1], bmin[2]]))
            assert depth == pytest.approx(0.3, abs=1e-3)
            assert np.allclose(col, np.clip(rgb * 0.75 * np.asarray(s.domain.wb), 0, 1), atol=1e-5)
            checked += 1
    assert checked >= 4


def test_boxes_collide_and_the_start_does_not(cenv, resets):
    starts = jax.jit(jax.vmap(cenv._collides))(resets.course.start_pos, resets.course)
    assert not np.any(np.asarray(starts))
    checked = 0
    for i in range(16):
        s = _one(resets, i)
        for k in _enabled(s.course):
            bmin, bmax = np.asarray(s.course.clutter[k])
            c = 0.5 * (bmin + bmax)
            assert bool(cenv._collides(jnp.asarray(c), s.course))
            near = np.array([bmin[0] - cenv.radius * 0.5, c[1], c[2]])   # outside, but within the vehicle radius
            if near[0] > -cenv.room[0] / 2 + cenv.radius + 0.01:
                assert bool(cenv._collides(jnp.asarray(near), s.course))
            checked += 1
    assert checked > 0


# ---------------------------------------------------------------- wall panels
WALL_POINT = {0: lambda a, z, X, Y: np.array([X / 2, a, z]), 2: lambda a, z, X, Y: np.array([-X / 2, a, z]),
              1: lambda a, z, X, Y: np.array([a, Y / 2, z]), 3: lambda a, z, X, Y: np.array([a, -Y / 2, z])}
WALL_IN = {0: np.array([-1.0, 0, 0]), 2: np.array([1.0, 0, 0]), 1: np.array([0, -1.0, 0]), 3: np.array([0, 1.0, 0])}
WALL_RIGHT = {0: np.array([0, 1.0, 0]), 2: np.array([0, -1.0, 0]), 1: np.array([-1.0, 0, 0]), 3: np.array([1.0, 0, 0])}


def test_panels_are_on_the_walls_and_change_their_colour(ccfg, cenv):
    e = Env(ccfg)
    dom = e.nominal_domain()
    rect = np.asarray(dom.panel_rect)
    assert rect.shape == (4, 3, 4) and dom.panel_rgb.shape == (4, 3, 3) and dom.panel_kind.shape == (4, 3)
    doms = jax.jit(jax.vmap(cenv.sample_domain))(jax.random.split(jax.random.PRNGKey(2), 32))
    kinds = np.asarray(doms.panel_kind)
    assert set(np.unique(kinds)) == {0, 1, 2}                           # windows, curtains, posters
    X, Y, Z = ccfg["course"]["room"]
    for w in range(4):
        L = Y if w in (0, 2) else X
        rr = np.asarray(doms.panel_rect)[:, w]
        assert np.all(rr[..., 0] >= -L / 2 - 1e-5) and np.all(rr[..., 1] <= L / 2 + 1e-5)
        assert np.all(rr[..., 0] < rr[..., 1]) and np.all(rr[..., 2] < rr[..., 3])
        assert np.all(rr[..., 2] >= -Z - 1e-5) and np.all(rr[..., 3] <= 1e-5)
    win = np.asarray(doms.panel_rgb)[kinds == 0]
    assert win.max() <= 0.36 and win.min() >= 0.1                       # dark windows
    s = e.reset(jax.random.PRNGKey(0))
    crs = s.course.replace(clutter=s.course.clutter[:0], clutter_rgb=s.course.clutter_rgb[:0], num=jnp.asarray(0))
    bare = dom.replace(panel_rect=dom.panel_rect[:, :0], panel_rgb=dom.panel_rgb[:, :0], panel_kind=dom.panel_kind[:, :0])
    changed = 0
    for w in range(4):
        a0, a1, z0, z1 = rect[w, -1]                                    # the last panel is drawn over the others
        a, z = a0 + 0.3 * (a1 - a0), 0.5 * (z0 + z1)
        target = WALL_POINT[w](a, z, X, Y)
        eye = target + 0.6 * WALL_IN[w]
        c_panel, d_panel = _ray(e, dom, crs, eye, target)
        c_bare, d_bare = _ray(e, bare, crs, eye, target)
        assert d_panel == pytest.approx(0.6, abs=1e-4) and d_bare == pytest.approx(d_panel)
        changed += not np.allclose(c_panel, c_bare, atol=1e-3)
        kind = int(dom.panel_kind[w, -1])
        if kind == 2:                                                   # a poster: its colour, flat, wall shading
            assert np.allclose(c_panel, np.clip(np.asarray(dom.panel_rgb[w, -1]) * 0.85, 0, 1), atol=1e-5)
    assert changed >= 3


# ---------------------------------------------------------------- wall image decals
def _write_image(path):
    img = np.zeros((21, 41, 3), np.uint8)                               # RGB: left red, centre column green, right blue
    img[:, :20] = (200, 40, 40)
    img[:, 20] = (40, 200, 40)
    img[:, 21:] = (40, 40, 200)
    img[:5] = (230, 230, 30)                                            # the top rows yellow
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return img.astype(np.float64) / 255.0


def test_decal_is_drawn_unmirrored_on_every_wall(tmp_path):
    img = _write_image(tmp_path / "decal.png")
    cfg = config.load(overrides=["course.num_gates=1", f"course.wall_images=[{{path: {tmp_path / 'decal.png'}, width_m: 0.6}}]"])
    e = Env(cfg)
    tex, hw = e.wall_images
    assert tex.shape[0] == 1 and tuple(np.asarray(hw[0])) == (21, 41)
    dom = e.nominal_domain()
    assert dom.decal_rect.shape == (1, 4) and dom.decal_wall.shape == (1,)
    r = np.asarray(dom.decal_rect[0])
    assert r[1] - r[0] == pytest.approx(0.6, abs=1e-5)
    assert r[3] - r[2] == pytest.approx(0.6 * 21 / 41, abs=1e-5)
    assert 1.2 - 1e-5 <= -0.5 * (r[2] + r[3]) <= 1.7 + 1e-5               # centre height above the floor
    s = e.reset(jax.random.PRNGKey(0))
    crs = s.course.replace(num=jnp.asarray(0))
    X, Y, _ = cfg["course"]["room"]
    h = 0.6 * 21 / 41
    for w in range(4):
        d = dom.replace(decal_wall=jnp.asarray([w]), decal_rect=jnp.asarray([[-0.3, 0.3, -1.5 - h / 2, -1.5 + h / 2]]))
        centre = WALL_POINT[w](0.0, -1.5, X, Y)
        eye = centre + 0.8 * WALL_IN[w]
        cases = [(centre, img[10, 20]), (centre - 0.15 * WALL_RIGHT[w], img[10, 5]), (centre + 0.15 * WALL_RIGHT[w], img[10, 35]),
                 (centre + np.array([0, 0, -h / 2 + 0.02]), img[1, 20])]
        for target, want in cases:
            col, _ = _ray(e, d, crs, eye, target, images=e.wall_images)
            assert np.allclose(col, want * 0.85, atol=1e-5), (w, target)
        off = centre + np.array([0, 0, 0.3])                            # below the decal: the plain wall
        col, _ = _ray(e, d, crs, eye, off, images=e.wall_images)
        col0, _ = _ray(e, d, crs, eye, off)
        assert np.allclose(col, col0)
    # without the images the decal fields do nothing
    col, _ = _ray(e, d, crs, eye, centre)
    assert not np.allclose(col, img[10, 20] * 0.85, atol=1e-3)


def test_missing_decal_file_is_skipped_with_a_warning():
    cfg = config.load(overrides=["course.num_gates=1", "course.wall_images=[{path: local_textures/no_such_file.jpg, width_m: 0.6}]"])
    with pytest.warns(UserWarning, match="no_such_file"):
        e = Env(cfg)
    assert e.wall_images is None
    assert e.nominal_domain().decal_rect.shape == (0, 4)
