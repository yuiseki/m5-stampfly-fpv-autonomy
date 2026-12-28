"""A room measured from photos (a dense point cloud in the gate's frame) as voxels, for the closed-loop simulation: the range of the
downward sensor and what the vehicle would touch. Coordinates: u [m] behind the gate's plane, v to its right, h above the floor.
The gate and its stand are not part of it (`without`): the simulator has its own. A room is private: its file stays out of git."""
import numpy as np

HALF_CONE = np.radians(12.5)      # the sensor's field of view is about 25 deg wide; it reports the nearest surface in it, or (reads="most") the one
                                  # that fills most of it: on 2026-12-28 the real ranges past the treadmill's edges fitted that better


class Room:
    def __init__(self, full, origin, voxel):
        self.full, self.origin, self.voxel = full, np.asarray(origin, float), float(voxel)
        ring = [(0.0, 0.0)] + [(f, a) for f, n in ((0.5, 6), (0.9, 12)) for a in np.arange(n) * 2 * np.pi / n]
        self.rays = np.array([[np.tan(HALF_CONE * f) * np.cos(a), np.tan(HALF_CONE * f) * np.sin(a), -1.0] for f, a in ring])
        self.rays /= np.linalg.norm(self.rays, axis=1, keepdims=True)

    @classmethod
    def from_points(cls, points, voxel=0.02, least=1, without=(), bounds=None):
        """least: so many points make a voxel full. without: boxes ((u0, u1), (v0, v1), (h0, h1)) to leave empty."""
        p = np.asarray(points, float)
        lo, hi = (p.min(0), p.max(0)) if bounds is None else np.asarray(bounds, float)
        keep = ((p >= lo) & (p <= hi)).all(1)
        for box in without:
            b = np.asarray(box, float)
            keep &= ~((p > b[:, 0]) & (p < b[:, 1])).all(1)
        lo = np.floor(lo / voxel) * voxel
        i = np.floor((p[keep] - lo) / voxel + 1e-6).astype(int)
        n = np.zeros(np.floor((hi - lo) / voxel + 1e-6).astype(int) + 1, int)
        np.add.at(n, tuple(i.T), 1)
        return cls(n >= least, lo, voxel)

    @classmethod
    def from_boxes(cls, boxes, bounds, voxel=0.02):
        """Furniture by hand: solid boxes ((u0, u1), (v0, v1), (h0, h1)) [m] in a room that reaches from bounds[0] to bounds[1]."""
        lo, hi = np.asarray(bounds, float)
        full = np.zeros(np.round((hi - lo) / voxel).astype(int), bool)
        for box in boxes:
            i = np.clip(np.round((np.asarray(box, float) - lo[:, None]) / voxel).astype(int), 0, None)
            full[tuple(slice(a, b) for a, b in i)] = True
        return cls(full, lo, voxel)

    def heights(self, below=1.05):
        """What lies on the floor, seen from above: per column the top [m] of the highest full voxel under `below` (what hangs
        higher is not under a vehicle that flies there). With the grid's origin (u, v) and its cell [m]."""
        n = int(np.floor((below - self.origin[2]) / self.voxel))
        col = self.full[:, :, :max(n, 0)]
        top = np.where(col.any(2), (col.shape[2] - np.argmax(col[:, :, ::-1], 2)) * self.voxel + self.origin[2], 0.0)
        return top, self.origin[:2].copy(), self.voxel

    def save(self, path):
        np.savez_compressed(path, full=self.full, origin=self.origin, voxel=self.voxel)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["full"], d["origin"], float(d["voxel"]))

    def _is_full(self, p):
        i = np.floor((p - self.origin) / self.voxel + 1e-6).astype(int)
        inside = ((i >= 0) & (i < self.full.shape)).all(-1)
        out = np.zeros(inside.shape, bool)
        out[inside] = self.full[tuple(i[inside].T)]
        return out

    def range_down(self, p, roll=0.0, pitch=0.0, yaw=0.0, farthest=3.0, reads="nearest"):
        """The downward sensor's range [m] at p (u, v, h), attitude [rad] in the gate's frame, nose up and right side down positive."""
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        # body forward, right, down -> u, v, down
        R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]])
        d = (self.rays * [1.0, 1.0, -1.0]) @ R.T * [1.0, 1.0, -1.0]
        s = np.arange(0.02, farthest, self.voxel / 2)
        q = np.asarray(p, float) + s[:, None, None] * d
        hit = self._is_full(q) | (q[..., 2] <= 0.0)
        if reads == "most":
            return float(np.median(np.where(hit.any(0), s[hit.argmax(0)], farthest)))
        return float(s[hit.any(1).argmax()]) if hit.any() else farthest

    def touches(self, p, radius=0.06, half_height=0.025):
        """Does the vehicle, a flat cylinder at p (u, v, h), touch anything?"""
        a = np.arange(-radius, radius + 1e-9, self.voxel / 2)
        g = np.stack(np.meshgrid(a, a, np.arange(-half_height, half_height + 1e-9, self.voxel / 2), indexing="ij"), -1).reshape(-1, 3)
        g = g[np.hypot(g[:, 0], g[:, 1]) <= radius]
        return bool(self._is_full(np.asarray(p, float) + g).any())
