"""scripts/bake_background.py: the cube-map cameras it asks a renderer for, and the assembly of the rendered faces
into a background, round-trip: a scene whose colour depends only on direction comes back as that colour."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import jax.numpy as jnp
from PIL import Image

from stampfly_fpv import background as B

spec = importlib.util.spec_from_file_location("bake", Path(__file__).resolve().parents[1] / "scripts" / "bake_background.py")
bake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bake)


def _rot(ax, ang):
    c, s = np.cos(ang), np.sin(ang)
    i, j = [(1, 2), (0, 2), (0, 1)][ax]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def test_views_and_assembly_round_trip(tmp_path):
    R = _rot(2, 0.7) @ _rot(0, 2.0)                     # gate frame -> reconstruction frame, any rotation
    scale, t = 4.0, np.array([1.0, -2.0, 0.5])          # reconstruction units per metre is 1 / scale here
    pose = {"R": R.tolist(), "t": t.tolist(), "units_per_m": 1.0 / scale}
    S = 16
    views = bake.cube_views(pose, origin=[-0.2, -0.1, -0.1], shape=[2, 2, 1], step=0.2, size=S)
    assert len(views) == 2 * 2 * 1 * 6
    for v in views:                                     # proper rotations only (renderers cannot mirror)
        assert np.linalg.det(np.asarray(v["R_c2w"])) > 0.999
    # "render": colour from the ray direction expressed in the gate frame
    img_dir = tmp_path / "faces"
    img_dir.mkdir()
    for v in views:
        u, w = np.meshgrid((np.arange(S) + 0.5 - S / 2) / (S / 2), (np.arange(S) + 0.5 - S / 2) / (S / 2))
        dc = np.stack([u, w, np.ones_like(u)], -1)
        dw = dc @ np.asarray(v["R_c2w"]).T
        dl = dw @ R                                     # reconstruction -> gate frame (R orthonormal)
        dl /= np.linalg.norm(dl, axis=-1, keepdims=True)
        Image.fromarray(np.uint8(np.rint((dl + 1) / 2 * 255))).save(img_dir / v["file"])
    (tmp_path / "views.json").write_text(json.dumps({"views": views, "origin": [-0.2, -0.1, -0.1],
                                                     "shape": [2, 2, 1], "step": 0.2, "size": S}))
    out = tmp_path / "bg.npz"
    bake.assemble(tmp_path / "views.json", img_dir, out)
    bg, meta = B.load(out)
    rng = np.random.default_rng(0)
    d = rng.normal(size=(200, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.tile([-0.1, 0.0, -0.1], (200, 1))
    col, _ = B.lookup(bg, jnp.asarray(o, jnp.float32), jnp.asarray(d, jnp.float32))
    err = np.abs(np.asarray(col) - (d + 1) / 2)
    assert np.median(err) < 0.04 and err.max() < 0.15     # texel quantisation at S = 16


def test_camera_centres_are_the_grid_points_in_the_reconstruction(tmp_path):
    R = _rot(1, 0.3)
    pose = {"R": R.tolist(), "t": [0.5, 0.0, 0.0], "units_per_m": 2.0}
    views = bake.cube_views(pose, origin=[0.0, 0.0, 0.0], shape=[2, 1, 1], step=0.5, size=8)
    c = {tuple(v["node"]): np.asarray(v["C"]) for v in views}
    assert np.allclose(c[(0, 0, 0)], [0.5, 0.0, 0.0])
    assert np.allclose(c[(1, 0, 0)], np.array([0.5, 0, 0]) + 2.0 * R @ [0.5, 0, 0])
