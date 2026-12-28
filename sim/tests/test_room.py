"""A room measured from photos, as voxels: what the downward sensor sees and what the vehicle would touch (stampfly_fpv/room.py)."""
import numpy as np
import pytest

from stampfly_fpv.room import Room


def points(boxes, step=0.01):
    """Points on the surfaces of boxes ((u0, u1), (v0, v1), (h0, h1)), heights above the floor."""
    out = []
    for b in boxes:
        ax = [np.arange(lo, hi + 1e-9, step) for lo, hi in b]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        edge = np.zeros(len(g), bool)
        for i, (lo, hi) in enumerate(b):
            edge |= (g[:, i] < lo + step / 2) | (g[:, i] > hi - step / 2)
        out.append(g[edge])
    return np.concatenate(out)


@pytest.fixture(scope="module")
def room():
    return Room.from_points(points([((0.2, 0.8), (-0.4, 0.4), (0.0, 0.28)), ((-0.8, -0.4), (0.5, 0.9), (1.2, 1.6))]), voxel=0.02)


def test_the_range_is_to_what_lies_below(room):
    assert room.range_down((-0.5, 0.0, 0.85)) == pytest.approx(0.85, abs=0.03)
    assert room.range_down((0.5, 0.0, 0.85)) == pytest.approx(0.57, abs=0.03)
    assert room.range_down((-0.6, 0.7, 0.85)) == pytest.approx(0.85, abs=0.03)             # what hangs above it does not count


def test_near_an_edge_the_sensor_sees_the_nearer_surface_before_it_is_over_it(room):
    assert room.range_down((0.12, 0.0, 0.85)) < 0.65 and room.range_down((0.0, 0.0, 0.85)) > 0.8
    assert room.range_down((0.0, 0.0, 0.85), pitch=np.radians(20)) < 0.75                   # nose up: it looks ahead


def test_it_can_read_what_fills_most_of_its_view_instead(room):
    assert room.range_down((0.12, 0.0, 0.85)) < 0.65 and room.range_down((0.12, 0.0, 0.85), reads="most") > 0.8
    assert room.range_down((0.28, 0.0, 0.85), reads="most") == pytest.approx(0.57, abs=0.03)


def test_it_knows_what_it_touches(room):
    assert not room.touches((-0.5, 0.0, 0.85)) and not room.touches((0.5, 0.0, 0.36))
    assert room.touches((0.5, 0.0, 0.30)) and room.touches((-0.6, 0.45, 1.4)) and not room.touches((-0.6, 0.35, 1.4))


def test_a_box_can_be_taken_out_and_single_stray_points_do_not_count():
    p = points([((0.2, 0.8), (-0.4, 0.4), (0.0, 0.28))])
    r = Room.from_points(np.r_[p, [[-0.5, 0.0, 0.5]]], voxel=0.02, least=2, without=[((0.0, 1.0), (-0.5, 0.0), (0.05, 1.0))])
    assert r.range_down((-0.5, 0.0, 0.85)) > 0.8                                              # the stray point
    assert r.range_down((0.5, -0.2, 0.85)) > 0.8 and r.range_down((0.5, 0.25, 0.85)) < 0.6


def test_it_is_saved_and_read(room, tmp_path):
    room.save(tmp_path / "r.npz")
    again = Room.load(tmp_path / "r.npz")
    assert again.range_down((0.5, 0.0, 0.85)) == room.range_down((0.5, 0.0, 0.85))


def test_a_room_can_be_put_together_from_boxes():
    r = Room.from_boxes([((0.2, 0.8), (-0.4, 0.4), (0.0, 0.28)), ((-0.8, -0.4), (0.5, 0.9), (1.2, 1.6))], bounds=((-1, -1, 0), (1, 1, 2)))
    assert r.range_down((0.5, 0.0, 0.85)) == pytest.approx(0.57, abs=0.03) and r.range_down((-0.5, 0.0, 0.85)) == pytest.approx(0.85, abs=0.03)
    assert r.touches((-0.6, 0.7, 1.4)) and not r.touches((-0.6, 0.7, 1.0))


def test_its_heights_from_above_leave_out_what_hangs_higher():
    r = Room.from_boxes([((0.2, 0.8), (-0.4, 0.4), (0.0, 0.28)), ((-0.8, -0.4), (0.5, 0.9), (1.2, 1.6))], bounds=((-1, -1, 0), (1, 1, 2)))
    top, origin, cell = r.heights()
    at = lambda u, v: top[int((u - origin[0]) / cell), int((v - origin[1]) / cell)]                  # noqa: E731
    assert at(0.5, 0.0) == pytest.approx(0.28, abs=0.021) and at(-0.6, 0.7) == 0.0 and at(-0.5, 0.0) == 0.0
