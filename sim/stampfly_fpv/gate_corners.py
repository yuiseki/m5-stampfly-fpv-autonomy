"""The gate's eight corners as image points: projection, a small network that finds them, and the camera position
they give.

Frames: the gate frame of course.gate_rot (u through the gate in the direction it is flown, v right, w down, origin
at the centre of the opening) and the camera frame (x right, y down, z along the optical axis). Pixels are those of
the sensor image (cfg["camera"], VGA). Corners are the front face's (the one the vehicle flies at), the opening's
four first, then the frame's four, each clockwise from the top left as the approaching vehicle sees them.

The network never outputs a position. Knowing the gate's measured size, the position follows from the corners and
the vehicle's own roll and pitch by least squares (robust_pose), so a wrong detection shows up as a residual.
"""
from itertools import combinations

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from .render import undistort_points

N_CORNERS = 8
SIGMA = 1.5          # [heatmap pixels] of the training targets


def corner_points(cc):
    """(8, 3) corners in the gate frame from the course configuration."""
    h = cc["gate_inner"] / 2
    o, d = h + cc["gate_border"], cc["gate_depth"] / 2
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    vw = np.concatenate([sq * h, sq * o])
    return np.c_[np.full(8, -d), vw]


def rot_to_quat(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def distort(xn, yn, cam):
    """Normalised image coordinates -> sensor pixels. Far outside the lens's field the polynomial folds back, so the
    radius is held at the image diagonal's: such points stay outside the image."""
    xp = jnp if isinstance(xn, jnp.ndarray) else np
    r2 = xp.minimum(xn * xn + yn * yn, 4.0)
    f = 1 + cam["k1"] * r2 + cam["k2"] * r2 * r2
    return cam["fx"] * xn * f + cam["cx"], cam["fy"] * yn * f + cam["cy"]


def project(points, p, R, cam, fov_scale=1.0):
    """points (N, 3) in the gate frame, the camera at p with R (camera -> gate) -> pixels (N, 2), depth (N,).
    Works on numpy and jax arrays. Points behind the camera get pixels far outside the image."""
    xp = jnp if any(isinstance(a, jnp.ndarray) for a in (p, R)) else np
    c = (points - p) @ R
    z = xp.where(c[:, 2] > 1e-3, c[:, 2], 1e-3)
    u, v = distort(fov_scale * c[:, 0] / z, fov_scale * c[:, 1] / z, cam)
    uv = xp.stack([u, v], 1)
    return xp.where((c[:, 2] > 1e-3)[:, None], uv, -1e4), c[:, 2]


# ------------------------------------------------------------------------------------------ network
def _grid(shape, cam):
    """Sensor pixel coordinates of the heatmap cell centres."""
    H, W = shape
    sx, sy = cam["width"] / W, cam["height"] / H
    return (jnp.arange(W) + 0.5) * sx - 0.5, (jnp.arange(H) + 0.5) * sy - 0.5, sx


def make_heatmaps(uv, shape, cam, sigma=SIGMA):
    """Training targets (H, W, 8): a Gaussian at each corner inside the image, zero for the others."""
    gx, gy, s = _grid(shape, cam)
    inside = (uv[:, 0] > 0) & (uv[:, 0] < cam["width"] - 1) & (uv[:, 1] > 0) & (uv[:, 1] < cam["height"] - 1)
    ex = jnp.exp(-0.5 * ((gx[:, None] - uv[:, 0]) / (s * sigma)) ** 2)
    ey = jnp.exp(-0.5 * ((gy[:, None] - uv[:, 1]) / (s * sigma)) ** 2)
    return ey[:, None] * ex[None] * inside


def decode(hm, cam=None):
    """(H, W, 8) heatmaps -> pixels (8, 2) and confidence (8,): the peak cell, refined along each axis from the logs
    of its neighbours (exact for a Gaussian; at the border, where one neighbour is missing, from its known width)."""
    H, W, K = hm.shape
    sx, sy = (640 if cam is None else cam["width"]) / W, (480 if cam is None else cam["height"]) / H
    flat = hm.reshape(-1, K)
    i = jnp.argmax(flat, 0)
    y, x, k = i // W, i % W, jnp.arange(K)

    def log_at(yy, xx):
        return jnp.log(jnp.maximum(hm[jnp.clip(yy, 0, H - 1), jnp.clip(xx, 0, W - 1), k], 1e-4))

    def refine(before, peak, after, at_start, at_end):
        curve = before - 2 * peak + after
        mid = jnp.where(jnp.abs(curve) > 1e-6, 0.5 * (before - after) / curve, 0.0)
        start = (after - peak) * SIGMA ** 2 + 0.5
        end = -(before - peak) * SIGMA ** 2 - 0.5
        return jnp.clip(jnp.where(at_start, start, jnp.where(at_end, end, mid)), -1.0, 1.0)
    c = log_at(y, x)
    dx = refine(log_at(y, x - 1), c, log_at(y, x + 1), x == 0, x == W - 1)
    dy = refine(log_at(y - 1, x), c, log_at(y + 1, x), y == 0, y == H - 1)
    return jnp.stack([(x + dx + 0.5) * sx - 0.5, (y + dy + 0.5) * sy - 0.5], 1), flat[i, k]


class CornerNet(nn.Module):
    """Image (..., 240, 320, 3) in [0, 1] -> corner heatmap logits (..., 120, 160, 8). A small U-Net with strided
    and dilated convolutions: it has to see the whole gate to tell its corners apart, on a CPU, within a frame."""
    width: int = 16

    @nn.compact
    def __call__(self, x):
        if x.ndim == 3:                              # GroupNorm needs the batch axis
            return self(x[None])[0]
        w = self.width
        conv = lambda c, s=1, d=1, k=3: nn.Conv(c, (k, k), (s, s), kernel_dilation=(d, d), padding="SAME")   # noqa: E731
        norm = lambda y: nn.relu(nn.GroupNorm(num_groups=8)(y))         # noqa: E731
        x = x - 0.5
        a = norm(conv(w, 2, k=5)(x))                 # 120 x 160
        b = norm(conv(2 * w, 2)(a))                  # 60 x 80
        b = norm(conv(2 * w)(b))
        c = norm(conv(4 * w, 2)(b))                  # 30 x 40
        c = norm(conv(4 * w)(c))
        d = norm(conv(6 * w, 2)(c))                  # 15 x 20
        for dil in (1, 2, 4, 1):
            d = d + norm(conv(6 * w, d=dil)(d))
        up = lambda y: jnp.repeat(jnp.repeat(y, 2, -3), 2, -2)           # noqa: E731
        c = norm(conv(4 * w)(jnp.concatenate([up(norm(conv(4 * w, k=1)(d))), c], -1)))
        b = norm(conv(2 * w)(jnp.concatenate([up(norm(conv(2 * w, k=1)(c))), b], -1)))
        a = norm(conv(2 * w)(jnp.concatenate([up(norm(conv(w, k=1)(b))), a], -1)))
        return nn.Conv(N_CORNERS, (1, 1), bias_init=nn.initializers.constant(-4.0))(a)


# ------------------------------------------------------------------------------------------ geometry
def _rays(uv, cam):
    x, y = undistort_points((uv[:, 0] - cam["cx"]) / cam["fx"], (uv[:, 1] - cam["cy"]) / cam["fy"], cam["k1"], cam["k2"])
    return np.c_[x, y, np.ones(len(x))]


def position_from_corners(uv, use, points, R, cam):
    """Camera position in the gate frame from pixels uv (N, 2) of points (N, 3), the attitude R (camera -> gate)
    being known, by linear least squares, and the RMS reprojection error [px]. Needs two or more corners."""
    use = np.asarray(use, bool)
    d = _rays(np.asarray(uv, float)[use], cam) @ R.T
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    X = points[use]
    w = 1.0
    p = None
    for _ in range(3):                      # weight by 1 / range: pixels, not metres, have equal errors
        M = (np.eye(3)[None] - d[:, :, None] * d[:, None, :]) * np.reshape(w, (-1, 1, 1))
        p = np.linalg.lstsq(M.sum(0), np.einsum("nij,nj->i", M, X), rcond=None)[0]
        w = 1.0 / np.maximum(((X - p) ** 2).sum(1), 1e-3)
    q, _ = project(X, p, R, cam)
    return p, float(np.sqrt(((q - np.asarray(uv)[use]) ** 2).sum(1).mean()))


def pose_from_corners(uv, use, points, rot, cam, yaw0, iters=6):
    """Position and heading, with roll and pitch from the vehicle: rot(yaw) gives R (camera -> gate). Gauss-Newton on
    the reprojection error from yaw0. Returns p, yaw, RMS error [px]. Needs three or more corners."""
    use = np.asarray(use, bool)
    X, m = points[use], np.asarray(uv, float)[use]
    p, _ = position_from_corners(uv, use, points, rot(yaw0), cam)
    th = np.r_[p, yaw0]
    f = lambda t: (project(X, t[:3], rot(t[3]), cam)[0] - m).reshape(-1)     # noqa: E731
    r = f(th)
    for _ in range(iters):
        J = np.stack([(f(th + e) - r) / 1e-5 for e in np.eye(4) * 1e-5], 1)
        step = np.linalg.lstsq(J.T @ J + 1e-6 * np.eye(4), -J.T @ r, rcond=None)[0]
        new = th + step
        rn = f(new)
        if not np.isfinite(rn).all() or rn @ rn > r @ r:
            break
        th, r = new, rn
    return th[:3], float(th[3]), float(np.sqrt((r ** 2).sum() / use.sum()))


def robust_pose(uv, use, points, rot, cam, yaw0, tol=6.0, min_corners=3):
    """pose_from_corners on the largest set of corners that agree within tol [px]. Returns p, yaw, the corners used,
    RMS error, or None if fewer than min_corners agree. With only three used there is one residual to spare, so the
    caller should check the pose against its prediction."""
    idx = np.flatnonzero(use)
    if len(idx) < min_corners:
        return None
    best = None
    for keep in [idx] + [np.array(c) for c in combinations(idx, 3)]:
        u = np.zeros(len(points), bool)
        u[keep] = True
        p, y, _ = pose_from_corners(uv, u, points, rot, cam, yaw0, iters=4)
        q, z = project(points, p, rot(y), cam)
        if p[0] > points[0, 0]:                  # behind the front face: these corners could not be seen
            continue
        e = np.linalg.norm(q - uv, axis=1)
        ok = np.asarray(use, bool) & (e < tol) & (z > 0)
        score = (ok.sum(), -e[ok].sum() if ok.any() else -np.inf)
        if best is None or score > best[0]:
            best = (score, ok, y)
        if len(keep) == len(idx) and ok.sum() == len(idx):
            break
    if best is None or best[1].sum() < min_corners:
        return None
    p, y, res = pose_from_corners(uv, best[1], points, rot, cam, best[2])
    return p, y, best[1], res
