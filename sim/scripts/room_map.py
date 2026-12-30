"""The camera's position from the room itself: pictures matched against views drawn from a 3D Gaussian splat of the room.

The gate's corners place the vehicle only while they are in the picture, and they leave it 0.35 m before the gate. The
room is in every picture. Two steps, both outside the flight tool:

  views    a grid of camera poses in the flight volume (gate frame: u through the gate, v right, w down), written as a
           COLMAP text model for the splat's renderer (Brush: `brush-cli <dir> --with-viewer false` on a dataset whose
           images are placeholders; any renderer that takes COLMAP poses will do)
  locate   for each picture: XFeat keypoints, LighterGlue matches against the nearest map views (all of them until a
           first position is known), the matched map keypoints' 3D points from the splat, PnP with RANSAC (3 px)

  python scripts/room_map.py views  --gate-pose gate_pose.json --out map/
  python scripts/room_map.py locate --gate-pose gate_pose.json --splat room.ply --views map/views.txt \\
         --view-images map/images --intrinsics ../calib/xiao_intrinsics.json --xfeat <accelerated_features checkout> \\
         --pictures list.txt --out positions.json

gate_pose.json: {"R": 3x3, "t": 3, "units_per_m": s}, the gate frame in the splat's frame (X = t + s R p).
Needs torch, opencv and a checkout of https://github.com/verlab/accelerated_features (Apache-2.0), not the simulator's
environment. A position with fewer than 30 inliers is not to be used: 6 to 30 gave 48 cm once. Measured on the author's
recordings (docs/sim/room-map.md): 1.5 cm median against photogrammetry, 99 to 170 ms a picture on four CPU threads.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


def grid(front=1.6, back=1.0, left=0.1, right=1.01, step=0.4, heights=(0.0, -0.3), headings=8, half_outer=0.29):
    """Camera poses (u, v, w, heading [rad]) over the flight volume; none inside the gate's frame."""
    out = []
    for u in np.arange(-front, back + 1e-6, step):
        for v in np.arange(-left, right + 1e-6, 0.925 * step):
            if abs(u) < 0.15 and 0.18 < abs(v) < half_outer + 0.11:
                continue
            for w in heights:
                out += [(u, v, w, k * 2 * np.pi / headings) for k in range(headings)]
    return out


def views(a):
    g = json.load(open(a.gate_pose))
    R, t, s = np.array(g["R"]), np.array(g["t"]), g["units_per_m"]
    out = Path(a.out)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    rows, index = [], []
    for n, (u, v, w, ya) in enumerate(grid(a.front, a.back, a.left, a.right, a.step)):
        fwd, down = R @ np.array([np.cos(ya), np.sin(ya), 0.0]), R @ np.array([0.0, 0.0, 1.0])
        Rm = np.stack([np.cross(down, fwd), down, fwd])                       # splat frame -> camera (x right, y down, z forward)
        tt = -Rm @ (t + s * R @ np.array([u, v, w]))
        pose = " ".join(f"{x:.9f}" for x in (*rot_to_quat(Rm), *tt))
        rows.append(f"{n + 1} {pose} 1 m{n:04d}.jpg\n\n")
        index.append(f"m{n:04d} {u:.2f} {v:.2f} {w:.2f} {np.degrees(ya):.0f} {pose}\n")
    (out / "sparse" / "0" / "images.txt").write_text("".join(rows))
    (out / "sparse" / "0" / "points3D.txt").write_text("")
    (out / "views.txt").write_text("".join(index))
    print(f"{len(index)} views; add cameras.txt (the camera the vehicle carries) and placeholder images, then render")


def seen(a):
    """The pictures the camera of simulated flights took, to be drawn from the splat: from the logs of
    closed_loop_gate.py --log-camera (t, position, rotation camera -> gate frame) a dataset like that of the map's views."""
    g = json.load(open(a.gate_pose))
    R, t, s = np.array(g["R"]), np.array(g["t"]), g["units_per_m"]
    out = Path(a.out)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    rows, index = [], []
    for path in a.cameras:
        log = np.loadtxt(path, delimiter=",", ndmin=2)
        ticks = np.arange(log[0, 0], log[-1, 0] + 1e-6, 1.0 / a.rate)
        for r in log[np.clip(np.searchsorted(log[:, 0], ticks - 1e-6), 0, len(log) - 1)]:
            Rm = (R @ r[4:13].reshape(3, 3)).T
            pose = " ".join(f"{x:.9f}" for x in (*rot_to_quat(Rm), *(-Rm @ (t + s * R @ r[1:4]))))
            n = len(rows)
            rows.append(f"{n + 1} {pose} 1 s{n:05d}.jpg\n\n")
            index.append(f"s{n:05d} {r[1]:.4f} {r[2]:.4f} {r[3]:.4f} {Path(path).stem.split('_')[0]}:{r[0]:.2f} {pose}\n")
    (out / "sparse" / "0" / "images.txt").write_text("".join(rows))
    (out / "sparse" / "0" / "points3D.txt").write_text("")
    (out / "seen.txt").write_text("".join(index))
    print(f"{len(index)} pictures; add cameras.txt and placeholder images, then render")


def splat_points(path, units_per_m, min_opacity=0.6, max_size=0.05):
    """Centres of the splats that are a surface: opaque and small [m]."""
    with open(path, "rb") as f:
        n, props = 0, []
        while True:
            line = f.readline()
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.startswith(b"property"):
                props.append((line.split()[2].decode(), "<f4"))
            if line.startswith(b"end_header"):
                break
        G = np.frombuffer(f.read(n * 4 * len(props)), dtype=props)
    opacity = 1 / (1 + np.exp(-G["opacity"]))
    size = np.exp(np.max([G["scale_0"], G["scale_1"], G["scale_2"]], 0)) / units_per_m
    keep = (opacity > min_opacity) & (size < max_size)
    return np.stack([G["x"], G["y"], G["z"]], 1)[keep].astype(np.float64)


class RoomMap:
    """The map views' keypoints with their 3D points, and pictures placed against them."""

    def __init__(self, a):
        import cv2
        import torch
        sys.path.insert(0, a.xfeat)
        here = os.getcwd()
        os.chdir(a.xfeat)                                                    # its weights are found relative to it
        from modules.xfeat import XFeat
        torch.set_num_threads(a.threads)
        self.cv2, self.torch, self.xf = cv2, torch, XFeat(top_k=1000)
        os.chdir(here)
        c = json.load(open(a.intrinsics))
        self.K, self.D = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]]), np.array(c["dist"][:4])
        g = json.load(open(a.gate_pose))
        self.Rg, self.tg, self.s = np.array(g["R"]), np.array(g["t"]), g["units_per_m"]
        X = splat_points(a.splat, self.s)
        rows = [line.split() for line in open(a.views)]
        self.at = np.array([[float(x) for x in v[1:4]] for v in rows])
        self.heading = np.radians([float(v[4]) for v in rows])
        self.map = []
        for v in rows:
            R, t = quat_to_rot([float(x) for x in v[5:9]]), np.array([float(x) for x in v[9:12]])
            F = self.features(str(Path(a.view_images) / (v[0] + ".jpg")), 800)
            self.map.append((F, self.points_at(F["keypoints"].cpu().numpy(), X, R, t)))
        self.desc = torch.stack([torch.nn.functional.pad(F["descriptors"], (0, 0, 0, 800 - len(F["descriptors"]))) for F, _ in self.map])
        self.keypoints, self.nearest, self.min_inliers = a.keypoints, a.nearest, a.min_inliers
        self.last, self.lost = None, 0
        print(f"{len(X)} surface points, {len(self.map)} views, keypoints with a 3D point: "
              f"{100 * np.mean([np.isfinite(p[:, 0]).mean() for _, p in self.map]):.0f} %", flush=True)

    def features(self, path, k):
        im = self.cv2.imread(path) if isinstance(path, str) else path
        t = self.torch.tensor(im[:, :, ::-1].copy()).permute(2, 0, 1)[None].float()
        o = self.xf.detectAndCompute(t, top_k=k)[0]
        o["image_size"] = (im.shape[1], im.shape[0])
        return o

    def points_at(self, kp, X, R, t, w=640, h=480):
        """The nearest surface point seen within 2 px of each keypoint of a view (NaN where there is none)."""
        Xc = X @ R.T + t
        idx = np.flatnonzero(Xc[:, 2] > 0.1)
        uv = np.round(self.cv2.projectPoints(Xc[idx], np.zeros(3), np.zeros(3), self.K, self.D)[0][:, 0]).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        uv, idx = uv[inside], idx[inside]
        order = np.argsort(-Xc[idx, 2])                                       # far ones first: the near ones overwrite them
        depth, which = np.full((h, w), np.inf), np.full((h, w), -1)
        depth[uv[order, 1], uv[order, 0]], which[uv[order, 1], uv[order, 0]] = Xc[idx[order], 2], idx[order]
        out = np.full((len(kp), 3), np.nan)
        for j, (x, y) in enumerate(np.round(kp).astype(int)):
            a, b = max(y - 2, 0), max(x - 2, 0)
            d = depth[a:y + 3, b:x + 3]
            if np.isfinite(d).any():
                out[j] = X[which[a:y + 3, b:x + 3][np.unravel_index(np.argmin(d), d.shape)]]
        return out

    def views_near(self, p, heading):
        turn = np.abs((self.heading - heading + np.pi) % (2 * np.pi) - np.pi)
        return np.argsort(np.linalg.norm(self.at - np.asarray(p, float), axis=1) + 0.6 * turn)[:self.nearest].tolist()

    def locate(self, path, near=None):
        """near: (position, heading) where the vehicle's filter has it. Without: where the last picture was.
        {pos, fwd (gate frame), matches, inliers, ms}; pos only with at least 6 inliers. Use it from min_inliers on."""
        cv2, torch, t0 = self.cv2, self.torch, time.time()
        Fq = self.features(path, self.keypoints)
        near = near or self.last
        if near is None:                                                 # anywhere: the 12 views that share most keypoints
            dq = Fq["descriptors"]
            score = torch.cat([(torch.einsum("qd,vkd->vqk", dq, self.desc[i:i + 24]).max(2).values > 0.82).sum(1)
                               for i in range(0, len(self.desc), 24)])
            top = torch.argsort(-score)[:12].tolist()
        else:                                                                 # near where it was, looking the way it looked
            top = self.views_near(*near)
        P2, P3 = [], []
        for vi in top:
            F, p3 = self.map[vi]
            try:
                a, _, pairs = self.xf.match_lighterglue(Fq, F, min_conf=0.2)
            except Exception:                                                 # no keypoints in one of the two
                continue
            if len(a) >= 8:
                ok = np.isfinite(p3[pairs[:, 1], 0])
                P2.append(a[ok])
                P3.append(p3[pairs[:, 1]][ok])
        r = dict(matches=int(sum(len(x) for x in P2)), inliers=0)
        if r["matches"] >= 12:
            P2, P3 = np.concatenate(P2).astype(np.float64), np.concatenate(P3)
            ok, rv, tv, inl = cv2.solvePnPRansac(P3, P2, self.K, self.D, reprojectionError=3.0, iterationsCount=2000,
                                                 confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
            if ok and inl is not None and len(inl) >= 6:
                _, rv, tv = cv2.solvePnP(P3[inl[:, 0]], P2[inl[:, 0]], self.K, self.D, rv, tv, useExtrinsicGuess=True,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
                Rm = cv2.Rodrigues(rv)[0]
                p = self.Rg.T @ (-Rm.T @ tv[:, 0] - self.tg) / self.s
                fwd = self.Rg.T @ Rm.T @ np.array([0.0, 0.0, 1.0])
                r.update(inliers=int(len(inl)), pos=[float(x) for x in p], fwd=[float(x) for x in fwd])
        r["ms"], r["tracked"] = 1e3 * (time.time() - t0), near is not None
        if r["inliers"] >= self.min_inliers:
            self.last, self.lost = (np.array(r["pos"]), float(np.arctan2(r["fwd"][1], r["fwd"][0]))), 0
        else:
            self.lost += 1
            if self.lost >= 3:
                self.last = None
        return r


def locate(a):
    m, out = RoomMap(a), {}
    base = Path(a.pictures).parent if a.picture_dir is None else Path(a.picture_dir)
    near = json.load(open(a.near)) if a.near else {}
    for name in open(a.pictures).read().split():
        out[name] = r = m.locate(str(base / name), near=(near[name][:3], near[name][3]) if name in near else None)
        print(name, r["matches"], r["inliers"], np.round(r.get("pos", []), 2), f"{r['ms']:.0f} ms", flush=True)
    json.dump(out, open(a.out, "w"))
    used = [r for r in out.values() if r["inliers"] >= a.min_inliers]
    print(f"{len(used)} of {len(out)} pictures placed; median {np.median([r['ms'] for r in out.values()]):.0f} ms a picture")


def serve(a):
    """In flight: pictures in (record.py --forward TOOL,HERE), positions out to the flight tool (fly_policy.py --room-positions)."""
    import socket
    sim = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(sim), str(sim.parent / "host")]
    from stampfly_fpv import room_positions as RP
    from xcam import forward
    m = RoomMap(a)
    host, port = a.listen.rsplit(":", 1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, int(port)))
    ms, t0 = [], [time.time()]

    def one(jpeg):
        im = m.cv2.imdecode(np.frombuffer(jpeg, np.uint8), m.cv2.IMREAD_COLOR)
        if im is None:
            return None
        r = m.locate(im)
        ms.append((r["ms"], r["inliers"]))
        if time.time() - t0[0] > 5.0:
            k = [n for _, n in ms]
            print(f"{len(ms) / (time.time() - t0[0]):.1f} pictures/s, {np.median([x for x, _ in ms]):.0f} ms each, "
                  f"{100 * np.mean(np.array(k) >= a.min_inliers):.0f} % placed", flush=True)
            ms.clear()
            t0[0] = time.time()
        return r
    host, port = a.to.rsplit(":", 1)
    print(f"matching what comes to {a.listen}, answers to {a.to}", flush=True)
    try:
        RP.serve(sock, (host, int(port)), one, forward.unpack)
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("views")
    v.add_argument("--gate-pose", required=True)
    v.add_argument("--out", required=True)
    for k, d in (("front", 1.6), ("back", 1.0), ("left", 0.1), ("right", 1.01), ("step", 0.4)):
        v.add_argument(f"--{k}", type=float, default=d, help="[m]")
    w = sub.add_parser("seen")
    w.add_argument("--gate-pose", required=True)
    w.add_argument("--cameras", nargs="+", required=True, help="NNN_camera.csv of closed_loop_gate.py --log-camera")
    w.add_argument("--rate", type=float, default=8.0, help="[1/s]")
    w.add_argument("--out", required=True)
    q, z = sub.add_parser("locate"), sub.add_parser("serve")
    for c in (q, z):
        for k in ("gate-pose", "splat", "views", "view-images", "intrinsics", "xfeat"):
            c.add_argument(f"--{k}", required=True)
        c.add_argument("--keypoints", type=int, default=500)
        c.add_argument("--nearest", type=int, default=3, help="map views matched once a position is known")
        c.add_argument("--min-inliers", type=int, default=30)
        c.add_argument("--threads", type=int, default=4)
    z.add_argument("--listen", default="0.0.0.0:5611", help="where record.py --forward sends the pictures")
    z.add_argument("--to", required=True, help="HOST:PORT, fly_policy.py --room-positions")
    for k in ("pictures", "out"):
        q.add_argument(f"--{k}", required=True)
    q.add_argument("--picture-dir", help="what the names in --pictures are relative to (default: its directory)")
    q.add_argument("--near", help="json: name -> [u, v, w, heading], where the vehicle's filter had it then")
    a = ap.parse_args()
    dict(views=views, seen=seen, locate=locate, serve=serve)[a.cmd](a)


if __name__ == "__main__":
    main()
