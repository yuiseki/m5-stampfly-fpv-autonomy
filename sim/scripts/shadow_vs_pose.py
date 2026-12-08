#!/usr/bin/env python3
"""Does the FPV student steer toward the gate on real frames? Compare a shadow replay (scripts/shadow_replay.py) with
camera poses of the same frames from photogrammetry.

    python scripts/shadow_vs_pose.py shadow.csv poses.csv --gate X Y Z --out-json result.json

poses.csv: frame_idx (index in the recording, the shadow CSV's `frame`), cam_x/y/z (camera centre) and r00..r22
(camera-to-world rotation, columns = camera x right, y down, z forward), in a world frame with z up, metres, and
--gate: the opening's centre in that frame. The camera's tilt on the vehicle does not matter here: the bearing is
taken in the camera's own frame.

For every policy step whose frame has a pose, the gate's bearing in the camera: azimuth (right positive) and
elevation (up positive), and the distance. Reported: per distance band, the Pearson correlation of the azimuth with
stick_yaw and stick_roll, and of the elevation with stick_thr, and how often the sign of yaw/roll agrees with the
side the gate is on (bearings within +-3 degrees are left out of the sign agreement), also balanced over the two
sides (the mean of the agreement on each side, so that a student with a constant bias cannot score above 0.5 when
the gate is mostly on one side; None when a side has under 5 steps). A student that steers toward
the gate gives positive correlations and agreement above 0.5; one that ignores it gives about 0 and 0.5.
Sticks are in the shadow CSV's convention (positive = right, up).
"""
import argparse
import csv
import json

import numpy as np

BANDS = ((0.0, 0.5), (0.5, 0.9), (0.9, 1.5), (1.5, 9.0))


def bearings(cam, R_c2w, gate):
    """Azimuth (right +) and elevation (up +) in radians, and distance, of `gate` seen from cameras at cam (N, 3) with
    camera-to-world rotations R_c2w (N, 3, 3) (camera x right, y down, z forward)."""
    v = np.einsum("nji,nj->ni", R_c2w, np.asarray(gate)[None] - cam)       # world -> camera: R^T (g - c)
    az = np.arctan2(v[:, 0], v[:, 2])
    el = np.arctan2(-v[:, 1], np.hypot(v[:, 0], v[:, 2]))
    return az, el, np.linalg.norm(v, axis=1)


def _corr(a, b):
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _agree(az, s, dead=np.radians(3.0)):
    m = np.abs(az) > dead
    if m.sum() == 0:
        return None
    return float(np.mean(np.sign(az[m]) == np.sign(s[m])))


def _agree_balanced(az, s, dead=np.radians(3.0), min_side=5):
    """Mean over the two sides of the per-side agreement: a constant bias scores 0.5 at most. None when a side has
    fewer than min_side samples."""
    per = []
    for side in (1, -1):
        m = (np.sign(az) == side) & (np.abs(az) > dead)
        if m.sum() < min_side:
            return None
        per.append(np.mean(np.sign(s[m]) == side))
    return float(np.mean(per))


def compare(rows, poses, gate):
    """rows: dicts with frame, stick_thr, stick_roll, stick_yaw; poses: {frame_idx: (cam (3,), R_c2w (3, 3))}."""
    sel = [r for r in rows if int(r["frame"]) in poses]
    if not sel:
        return {"steps": 0}
    cam = np.array([poses[int(r["frame"])][0] for r in sel])
    R = np.array([poses[int(r["frame"])][1] for r in sel])
    az, el, dist = bearings(cam, R, gate)
    yaw = np.array([float(r["stick_yaw"]) for r in sel])
    roll = np.array([float(r["stick_roll"]) for r in sel])
    thr = np.array([float(r["stick_thr"]) for r in sel])
    out = {"steps": len(sel), "frames": len({int(r["frame"]) for r in sel}), "bands": []}
    for lo, hi in BANDS:
        m = (dist >= lo) & (dist < hi) & (np.abs(az) < np.radians(60))      # the gate in front of the camera
        out["bands"].append({
            "dist": [lo, hi], "steps": int(m.sum()),
            "az_deg_mean_abs": float(np.degrees(np.abs(az[m])).mean()) if m.any() else None,
            "corr_az_yaw": _corr(az[m], yaw[m]), "corr_az_roll": _corr(az[m], roll[m]),
            "corr_el_thr": _corr(el[m], thr[m]),
            "n_right": int((m & (az > np.radians(3.0))).sum()), "n_left": int((m & (az < -np.radians(3.0))).sum()),
            "agree_yaw": _agree(az[m], yaw[m]), "agree_roll": _agree(az[m], roll[m]),
            "agree_yaw_balanced": _agree_balanced(az[m], yaw[m]),
            "agree_roll_balanced": _agree_balanced(az[m], roll[m])})
    return out


def read_poses(path):
    poses = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            cam = np.array([float(r[k]) for k in ("cam_x", "cam_y", "cam_z")])
            R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
            poses[int(r["frame_idx"])] = (cam, R)
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shadow_csv")
    ap.add_argument("poses_csv")
    ap.add_argument("--gate", type=float, nargs=3, required=True)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    with open(a.shadow_csv) as fh:
        rows = list(csv.DictReader(fh))
    res = compare(rows, read_poses(a.poses_csv), np.array(a.gate))
    s = json.dumps(res, indent=1)
    print(s)
    if a.out_json:
        open(a.out_json, "w").write(s + "\n")


if __name__ == "__main__":
    main()
