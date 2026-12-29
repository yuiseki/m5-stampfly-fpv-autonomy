"""scripts/room_map.py: the parts that need neither torch nor a splat."""
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location("room_map", Path(__file__).resolve().parents[1] / "scripts" / "room_map.py")
RM = importlib.util.module_from_spec(spec)
sys.modules["room_map"] = RM
spec.loader.exec_module(RM)


def test_no_view_stands_inside_the_gates_frame_and_every_place_looks_all_round():
    g = RM.grid()
    assert len(g) == 432 and len({(u, v, w) for u, v, w, _ in g}) * 8 == len(g)
    assert not [p for p in g if abs(p[0]) < 0.15 and 0.18 < abs(p[1]) < 0.4]


def test_the_views_are_where_the_gate_frame_says(tmp_path):
    c, s = np.cos(0.4), np.sin(0.4)
    pose = dict(R=[[c, -s, 0], [s, c, 0], [0, 0, 1]], t=[2.0, -1.0, 0.5], units_per_m=3.0)
    (tmp_path / "g.json").write_text(json.dumps(pose))
    RM.views(SimpleNamespace(gate_pose=str(tmp_path / "g.json"), out=str(tmp_path / "m"), front=1.6, back=1.0, left=0.1, right=1.01, step=0.4))
    rows = [line.split() for line in open(tmp_path / "m" / "views.txt")]
    model = [line.split() for line in open(tmp_path / "m" / "sparse" / "0" / "images.txt") if line.strip()]
    assert len(rows) == len(model) == 432 and model[5][-1] == rows[5][0] + ".jpg"
    for r in rows[::37]:
        u, v, w, deg = (float(x) for x in r[1:5])
        Rm, t = RM.quat_to_rot([float(x) for x in r[5:9]]), np.array([float(x) for x in r[9:12]])
        centre = -Rm.T @ t                                                  # in the splat's frame
        assert np.allclose(centre, np.array(pose["t"]) + 3.0 * np.array(pose["R"]) @ [u, v, w], atol=1e-6)
        ahead = np.array(pose["R"]).T @ Rm.T @ [0, 0, 1.0]                   # the camera's axis in the gate frame
        assert np.allclose(ahead, [np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0], atol=1e-6)
        assert np.allclose(np.array(pose["R"]).T @ Rm.T @ [0, 1.0, 0], [0, 0, 1], atol=1e-6)     # its y is down


def test_only_small_opaque_splats_are_a_surface(tmp_path):
    names = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"]
    rows = [(0, 0, 0, 3.0, np.log(0.03), np.log(0.02), np.log(0.01)),       # opaque, 1 cm at 3 units a metre: a surface
            (1, 0, 0, -3.0, np.log(0.03), np.log(0.02), np.log(0.01)),      # nearly transparent
            (2, 0, 0, 3.0, np.log(0.9), np.log(0.02), np.log(0.01))]        # 30 cm long: haze
    with open(tmp_path / "s.ply", "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex 3\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode())
        for r in rows:
            f.write(struct.pack("<7f", *r))
    assert np.allclose(RM.splat_points(str(tmp_path / "s.ply"), 3.0), [[0, 0, 0]])


def test_pictures_along_a_flight_are_drawn_from_where_its_camera_was(tmp_path):
    """The camera's log of the closed loop (position and rotation in the gate frame) -> a dataset to render."""
    a = np.radians(30.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    axes = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])               # camera (right, down, ahead) in body axes, as columns
    log = np.array([[k * 0.02, -1.0 + 0.01 * k, 0.2, -0.1, *(Rz @ axes).ravel()] for k in range(100)])
    np.savetxt(tmp_path / "000_camera.csv", log, delimiter=",")
    gate = dict(R=np.eye(3).tolist(), t=[1.0, 2.0, 3.0], units_per_m=2.0)
    (tmp_path / "gate.json").write_text(json.dumps(gate))
    RM.seen(SimpleNamespace(gate_pose=str(tmp_path / "gate.json"), cameras=[str(tmp_path / "000_camera.csv")], rate=10.0,
                                  out=str(tmp_path / "set")))
    rows = [line.split() for line in (tmp_path / "set" / "seen.txt").read_text().splitlines()]
    assert len(rows) == 20
    R, t = RM.quat_to_rot([float(x) for x in rows[0][5:9]]), np.array([float(x) for x in rows[0][9:12]])
    assert np.allclose(-R.T @ t, [1.0 - 2.0, 2.0 + 0.4, 3.0 - 0.2], atol=1e-4)       # where it was, in the splat's units
    assert np.allclose(R[2], [np.cos(a), np.sin(a), 0], atol=1e-4)                    # and it looks 30 deg to the right


def test_the_views_to_match_are_those_near_where_the_filter_has_the_vehicle():
    m = RM.RoomMap.__new__(RM.RoomMap)
    m.at, m.nearest = np.array([[-1.0, 0, 0], [-1.0, 0, 0], [0.6, 0.8, 0], [0.6, 0.8, 0]]), 1
    m.heading = np.radians([0.0, 180.0, 0.0, 180.0])
    assert m.views_near([-0.9, 0.1, 0.0], np.radians(10)) == [0]
    assert m.views_near([0.5, 0.7, 0.0], np.radians(-170)) == [3]
