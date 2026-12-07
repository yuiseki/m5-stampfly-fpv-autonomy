"""A background baked from a reconstruction of a real room (for example a 3D Gaussian Splatting model).

At every point of a regular grid the room is rendered into a cube map, colour and depth, with the gate and its stand
removed from the reconstruction. While rendering, a ray takes its colour and depth from the cube maps of the 8 grid
points around its origin, looked up by direction and blended trilinearly; the sim's own gate, table and clutter are
drawn over the background wherever they are nearer (render.render_rays(bg=...)). The grid is in the first gate's
frame: NED, origin at the centre of the opening, x through the gate in the direction it is flown, y to the right.

Cube faces, in order: +x, -x, +y, -y, +z, -z. On a face the two other axes, in increasing index order, are u (columns)
and v (rows), each from -1 to 1: face_dir(face, u, v) is the direction of that texel.

Interpolating cube maps between grid points ignores parallax: a near object seen from between two grid points appears
twice, faintly. With the grid step small against the distance to the room (0.1 m against 1 m or more) the error is a
few degrees.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class Background(NamedTuple):
    rgb: jnp.ndarray       # (Gx, Gy, Gz, 6, S, S, 3) uint8
    depth: jnp.ndarray     # (Gx, Gy, Gz, 6, S, S) float16, metres along the ray
    origin: jnp.ndarray    # (3,) position of grid point (0, 0, 0)
    step: jnp.ndarray      # () grid spacing [m]

    @staticmethod
    def from_arrays(rgb, depth, origin, step):
        """rgb in [0, 1] (float) or uint8."""
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        return Background(jnp.asarray(rgb), jnp.asarray(np.asarray(depth, np.float16)),
                          jnp.asarray(origin, jnp.float32), jnp.asarray(step, jnp.float32))


_OTHER = ((1, 2), (0, 2), (0, 1))     # the u, v axes of the faces of each major axis


def face_dir(face, u, v):
    """Unit direction of the texel at (u, v) on a face (numpy)."""
    a, neg = divmod(int(face), 2)
    d = np.zeros(3)
    d[a] = -1.0 if neg else 1.0
    d[_OTHER[a][0]], d[_OTHER[a][1]] = u, v
    return d / np.linalg.norm(d)


def dir_to_face(d):
    """d (N, 3) -> face (N,) int, u (N,), v (N,) in [-1, 1]."""
    ad = jnp.abs(d)
    a = jnp.argmax(ad, 1)
    m = jnp.take_along_axis(d, a[:, None], 1)[:, 0]
    face = 2 * a + (m < 0)
    iu = jnp.array([o[0] for o in _OTHER])[a]
    iv = jnp.array([o[1] for o in _OTHER])[a]
    am = jnp.maximum(jnp.abs(m), 1e-9)
    u = jnp.take_along_axis(d, iu[:, None], 1)[:, 0] / am
    v = jnp.take_along_axis(d, iv[:, None], 1)[:, 0] / am
    return face, u, v


def lookup(bg, o, d):
    """Colour (N, 3) in [0, 1] and depth (N,) of rays from o (N, 3) along unit d (N, 3), both in the grid's frame."""
    G = jnp.array(bg.rgb.shape[:3])
    S = bg.rgb.shape[4]
    face, u, v = dir_to_face(d)
    col_i = jnp.clip(jnp.floor((u + 1.0) * 0.5 * S), 0, S - 1).astype(jnp.int32)
    row_i = jnp.clip(jnp.floor((v + 1.0) * 0.5 * S), 0, S - 1).astype(jnp.int32)
    f = jnp.clip((o - bg.origin) / bg.step, 0.0, (G - 1).astype(jnp.float32))
    i0 = jnp.clip(jnp.floor(f), 0, jnp.maximum(G - 2, 0)).astype(jnp.int32)
    w = f - i0
    i1 = jnp.minimum(i0 + 1, G - 1)
    col = jnp.zeros((d.shape[0], 3))
    dep = jnp.zeros((d.shape[0],))
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                ix = jnp.where(cx, i1[:, 0], i0[:, 0])
                iy = jnp.where(cy, i1[:, 1], i0[:, 1])
                iz = jnp.where(cz, i1[:, 2], i0[:, 2])
                wt = (jnp.where(cx, w[:, 0], 1 - w[:, 0]) * jnp.where(cy, w[:, 1], 1 - w[:, 1])
                      * jnp.where(cz, w[:, 2], 1 - w[:, 2]))
                col = col + wt[:, None] * bg.rgb[ix, iy, iz, face, row_i, col_i].astype(jnp.float32)
                dep = dep + wt * bg.depth[ix, iy, iz, face, row_i, col_i].astype(jnp.float32)
    return col / 255.0, dep


def save(path, bg, meta=None):
    import json
    np.savez_compressed(path, rgb=np.asarray(bg.rgb), depth=np.asarray(bg.depth), origin=np.asarray(bg.origin),
                        step=np.asarray(bg.step), meta=np.array(json.dumps(meta or {})))


def load(path):
    import json
    z = np.load(path, allow_pickle=False)
    bg = Background.from_arrays(z["rgb"], z["depth"], z["origin"], float(z["step"]))
    return bg, json.loads(str(z["meta"]))
