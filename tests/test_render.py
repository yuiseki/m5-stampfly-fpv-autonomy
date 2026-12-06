"""Camera geometry of the renderer and the two degradation paths."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config, course as C, render as Rn, vehicle as V
from stampfly_fpv.env import Env


@pytest.fixture(scope="module")
def setup():
    cfg = config.load()
    env = Env(cfg)
    s = env.reset(jax.random.PRNGKey(0))
    return cfg, env, s


def _orange_centroid(img):
    m = (img[..., 0] > 0.8) & (img[..., 1] < 0.6) & (img[..., 2] < 0.3)
    v, u = np.nonzero(m)
    return u.mean(), v.mean(), m.sum()


def _front_of_gate(s, pitch_deg, dist=2.0):
    crs = s.course
    n = jnp.array([jnp.cos(crs.yaw[0]), jnp.sin(crs.yaw[0]), 0.0])
    dom = s.domain.replace(cam_pitch=jnp.radians(pitch_deg), cam_roll=jnp.asarray(0.0), cam_pos=s.domain.vp.com)
    pos = crs.pos[0] - dist * n
    q = V.euler_to_quat(0.0, 0.0, crs.yaw[0])
    return pos, q, dom


@pytest.mark.parametrize("pitch", [0.0, -10.0])
def test_gate_ahead_projects_to_principal_point(setup, pitch):
    cfg, env, s = setup
    cam = cfg["camera"]
    pos, q, dom = _front_of_gate(s, pitch)
    xy = Rn.pixel_rays(cam, 640, 480, 1)
    img = np.asarray(Rn.render_image(xy, 640, 480, 1, pos, q, dom, s.course, env.boxes, env.room))
    u, v, n = _orange_centroid(img)
    assert n > 500
    assert u == pytest.approx(cam["cx"], abs=4)
    # a camera tilted down sees the gate (at its own height) above the image centre: v = cy - fy tan(10 deg)
    expect_v = cam["cy"] - cam["fy"] * np.tan(np.radians(-pitch))
    assert v == pytest.approx(expect_v, abs=6)


def test_gate_size_in_pixels(setup):
    cfg, env, s = setup
    cam = cfg["camera"]
    pos, q, dom = _front_of_gate(s, 0.0, dist=2.0)
    xy = Rn.pixel_rays(cam, 640, 480, 1)
    img = np.asarray(Rn.render_image(xy, 640, 480, 1, pos, q, dom, s.course, env.boxes, env.room))
    m = (img[..., 0] > 0.8) & (img[..., 1] < 0.6) & (img[..., 2] < 0.3)
    cols = np.nonzero(m.any(0))[0]
    width_px = cols.max() - cols.min() + 1
    outer = cfg["course"]["gate_inner"] + 2 * cfg["course"]["gate_border"]
    # near the centre distortion is small: pinhole width fx * W / Z (front face at Z = 2 - depth/2)
    expect = cam["fx"] * outer / (2.0 - cfg["course"]["gate_depth"] / 2)
    assert width_px == pytest.approx(expect, rel=0.06)


def test_true_pipeline_is_jpeg_q75_and_small_surrogate_gap(setup):
    cfg, env, s = setup
    cam = cfg["camera"]
    xy = Rn.pixel_rays(cam, 640, 480, 1)
    vga = np.asarray(Rn.render_image(xy, 640, 480, 1, s.body.pos, s.body.quat, s.domain, s.course, env.boxes,
                                     env.room))
    small, dec, nbytes = Rn.true_pipeline(vga[None], 1.0, 1.0, 0.0, (64, 48))
    assert small.shape == (48, 64, 3) and dec.shape == (480, 640, 3)
    assert 5_000 < nbytes < 60_000
    xys = Rn.pixel_rays(cam, 64, 48, 2)
    sm = np.asarray(Rn.render_image(xys, 64, 48, 2, s.body.pos, s.body.quat, s.domain, s.course, env.boxes,
                                    env.room))
    assert np.abs(sm - small).mean() < 0.03


def test_surrogate_noise_and_quantisation(setup):
    _, _, s = setup
    img = jnp.full((48, 64, 3), 0.5)
    out = np.asarray(Rn.surrogate(img, img, s.domain.replace(noise_std=jnp.asarray(0.0)), jax.random.PRNGKey(0)))
    assert np.allclose(out * 255, np.round(out * 255))
    out2 = np.asarray(Rn.surrogate(img, img, s.domain.replace(noise_std=jnp.asarray(0.05)), jax.random.PRNGKey(0)))
    assert 0.03 < out2.std() < 0.07
