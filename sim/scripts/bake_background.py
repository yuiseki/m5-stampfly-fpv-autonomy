#!/usr/bin/env python3
"""Bake a background (stampfly_fpv/background.py) from any renderer of a reconstructed room, in two steps.

1. views: the cube-map cameras to render, one per grid point and face, as camera-to-world poses in the
   reconstruction's frame, and the same as a COLMAP text model (PINHOLE, 90 degree field of view) for renderers that
   read one (Brush, gsplat, nerfstudio):

     python scripts/bake_background.py views --pose gate_pose.json --origin -0.25 -1.2 -0.35 --shape 6 25 7 \
         --step 0.1 --size 128 --out bake/

   gate_pose.json gives the first gate's frame (NED, origin at the opening's centre, x through the gate in the
   direction it is flown, metres) in the reconstruction: {"R": 3x3, "t": [3], "units_per_m": s}, so that a point p
   in the gate frame is at t + s R p. --origin, --shape and --step set the grid, in the gate frame.
2. Render every view to bake/faces/<file> (RGB, size x size), with the real gate and its stand cut out of the
   reconstruction, then

     python scripts/bake_background.py assemble --views bake/views.json --faces bake/faces --out room.npz

   Without depth images the background is at 100 m everywhere, so the sim's gate and table are always drawn over it.

Renderers cannot mirror an image, so faces whose texel axes would make a left-handed camera are rendered with the
image u axis reversed and flipped back on assembly (the view's "mirror" flag).
"""
import argparse
import json
from pathlib import Path

import numpy as np

_OTHER = ((1, 2), (0, 2), (0, 1))


def _face_cam(face):
    """Camera-to-gate rotation of a face (columns: image x, image y, optical axis) and whether u is reversed."""
    a, neg = divmod(face, 2)
    e = np.eye(3)
    Rcl = np.stack([e[_OTHER[a][0]], e[_OTHER[a][1]], (-1.0 if neg else 1.0) * e[a]], 1)
    mirror = np.linalg.det(Rcl) < 0
    if mirror:
        Rcl[:, 0] *= -1
    return Rcl, bool(mirror)


def cube_views(pose, origin, shape, step, size):
    R, t, s = np.asarray(pose["R"], float), np.asarray(pose["t"], float), float(pose["units_per_m"])
    views = []
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                p = np.asarray(origin, float) + step * np.array([i, j, k])
                C = t + s * R @ p
                for f in range(6):
                    Rcl, mirror = _face_cam(f)
                    views.append({"node": [i, j, k], "face": f, "mirror": mirror, "C": C.tolist(),
                                  "R_c2w": (R @ Rcl).tolist(), "file": f"n{i:02d}_{j:02d}_{k:02d}_f{f}.png"})
    return views


def _rot2q(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def write_colmap(views, size, out):
    out = Path(out)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    f = size / 2
    (out / "sparse" / "0" / "cameras.txt").write_text(f"1 PINHOLE {size} {size} {f} {f} {size / 2} {size / 2}\n")
    lines = []
    for n, v in enumerate(views):
        Rw2c = np.asarray(v["R_c2w"]).T
        tv = -Rw2c @ np.asarray(v["C"])
        q = _rot2q(Rw2c)
        lines.append(f"{n + 1} " + " ".join(f"{x:.17g}" for x in (*q, *tv)) + f" 1 {v['file']}\n\n")
    (out / "sparse" / "0" / "images.txt").write_text("".join(lines))
    (out / "sparse" / "0" / "points3D.txt").write_text("")


def assemble(views_json, faces_dir, out, depth_dir=None):
    from PIL import Image
    from stampfly_fpv import background as B
    spec = json.loads(Path(views_json).read_text())
    G, S = spec["shape"], spec["size"]
    rgb = np.zeros((*G, 6, S, S, 3), np.uint8)
    dep = np.full((*G, 6, S, S), 100.0, np.float32)
    for v in spec["views"]:
        im = np.asarray(Image.open(Path(faces_dir) / v["file"]).convert("RGB"))
        assert im.shape[:2] == (S, S), (v["file"], im.shape)
        if v["mirror"]:
            im = im[:, ::-1]
        i, j, k = v["node"]
        rgb[i, j, k, v["face"]] = im
        if depth_dir is not None:
            d = np.load(Path(depth_dir) / (Path(v["file"]).stem + ".npy"))
            dep[i, j, k, v["face"]] = d[:, ::-1] if v["mirror"] else d
    bg = B.Background.from_arrays(rgb, dep, spec["origin"], spec["step"])
    B.save(out, bg, meta={k: spec[k] for k in ("origin", "shape", "step", "size")} | {"pose": spec.get("pose")})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("views")
    a.add_argument("--pose", required=True)
    a.add_argument("--origin", type=float, nargs=3, required=True)
    a.add_argument("--shape", type=int, nargs=3, required=True)
    a.add_argument("--step", type=float, required=True)
    a.add_argument("--size", type=int, default=128)
    a.add_argument("--out", required=True)
    b = sub.add_parser("assemble")
    b.add_argument("--views", required=True)
    b.add_argument("--faces", required=True)
    b.add_argument("--depth", help="optional directory of <view>.npy depth maps [m along the ray]")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "views":
        pose = json.loads(Path(args.pose).read_text())
        views = cube_views(pose, args.origin, args.shape, args.step, args.size)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        Path(args.out, "views.json").write_text(json.dumps({"views": views, "origin": args.origin, "shape": args.shape,
                                                            "step": args.step, "size": args.size, "pose": pose}))
        write_colmap(views, args.size, args.out)
        print(f"{len(views)} views -> {args.out}")
    else:
        assemble(args.views, args.faces, args.out, args.depth)
        print(f"-> {args.out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
