"""Host protocol tests: python -m pytest host/tests -q   (golden frames come from protocol/test, the C side)"""
import os
import random
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa import proto  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


@pytest.fixture(scope="module")
def golden():
    subprocess.run(["make", "-s", "-C", os.path.join(ROOT, "protocol", "test"), "test_protocol"], check=True)
    out = subprocess.run([os.path.join(ROOT, "protocol", "test", "test_protocol"), "--golden"], check=True,
                         capture_output=True, text=True).stdout
    return {name: bytes.fromhex(hexs) for name, hexs in (l.split() for l in out.splitlines())}


def test_crc_known_vector():
    assert proto.crc16(b"123456789") == 0x29B1


def test_vel_matches_c(golden):
    assert proto.vel(513, 0.5, -0.25, 0.125, -1.0) == golden["vel"]


def test_stick_matches_c_and_parses(golden):
    assert proto.stick(11, 0.625, -0.25, 0.5, -0.125) == golden["stick"]
    f = proto.parse(golden["stick"])
    assert f.type == "stick" and f.seq == 11
    assert (f.throttle, f.roll, f.pitch, f.yaw) == (0.625, -0.25, 0.5, -0.125)


def test_action_matches_c(golden):
    assert proto.action(2, proto.ACT_LAND) == golden["action"]


def test_telem_parses_c_frame(golden):
    t = proto.parse(golden["telem"])
    assert t.type == "telem"
    assert t.seq == 9 and t.t_us == 123456789 and t.state == 3 and t.mode == 2
    assert t.armed and t.flying
    assert t.arm_block == 7 and t.guid_mode == 1 and t.guidance_active and t.takeoff_reached
    assert (t.guid_alt_m, t.throttle_axis, t.thrust_n, t.ctrl_vz_up) == (0.5, -0.25, 0.375, 0.125)
    assert t.battery_pct == 87 and t.battery_mv == 4012 and t.last_cmd_seq == 513 and t.cmd_age_ms == 21
    assert t.pos == pytest.approx([0.1, 0.2, 0.3]) and t.accel[2] == pytest.approx(-9.8)
    assert t.tof_bottom_mm == 512 and t.motor == (400, 410, 420, 430) and t.rssi == -48
    assert (t.flow_dx, t.flow_dy, t.flow_n, t.flow_squal) == (-37, 12, 2, 150)
    assert t.gyro_avg == [0.25, -0.5] and t.gyro_n == 8
    assert (t.accel_z_avg, t.accel_z_std, t.accel_z_min, t.accel_z_max, t.accel_n) == (-9.75, 1.5, -14.0, -6.5, 8)
    assert t.accel_bias_z == 0.125
    assert t.accel_xy_avg == [0.25, -0.75] and t.accel_xy_std == [2.5, 1.25]


def test_parse_rejects_corruption(golden):
    bad = bytearray(golden["vel"])
    bad[8] ^= 1
    assert proto.parse(bytes(bad)) is None
    assert proto.parse(golden["vel"][:-1]) is None


def test_text_roundtrip_and_limits():
    f = proto.text(3, "go 50 0 0 30")
    p = proto.parse(f)
    assert p.type == "text" and p.seq == 3 and p.text == "go 50 0 0 30"
    with pytest.raises(ValueError):
        proto.text(1, "x" * 65)
    with pytest.raises(ValueError):
        proto.text(1, "land\nemergency")


def test_pong_parse():
    import struct
    body = struct.pack("<4sHIII", b"SA\x01\x84", 5, 1, 2, 3)
    f = body + struct.pack("<H", proto.crc16(body))
    p = proto.parse(f)
    assert p.type == "pong" and (p.seq, p.host_us, p.dev_rx_us, p.dev_tx_us) == (5, 1, 2, 3)


def test_cobs_roundtrip():
    rng = random.Random(1)
    for _ in range(1000):
        n = rng.randrange(0, 600)
        data = bytes(0 if rng.random() < 0.25 else rng.randrange(256) for _ in range(n))
        enc = proto.cobs_encode(data)
        assert 0 not in enc
        assert proto.cobs_decode(enc) == data
    assert proto.cobs_decode(bytes([5, 1, 2])) is None


def test_deframer_splits_stream_and_survives_garbage():
    d = proto.Deframer()
    f1, f2 = proto.vel(1, 0, 0, 0, 0), proto.action(2, proto.ACT_HOVER)
    stream = b"\xff\x13garbage\x00" + proto.cobs_encode(f1) + b"\x00" + proto.cobs_encode(f2) + b"\x00"
    frames = []
    for i in range(0, len(stream), 3):  # arrives in small pieces
        frames += d.feed(stream[i:i + 3])
    assert frames == [f1, f2]


def test_bench_matches_c(golden):
    assert proto.bench(7, proto.BENCH_ALL, 30, 20000) == golden["bench"]


def test_guide_round_trip():
    f = proto.parse(proto.guide(7, -0.25, 0.1, -0.2, 0.3))
    assert f.type == "guide" and f.seq == 7 and abs(f.climb + 0.25) < 1e-6 and abs(f.pitch + 0.2) < 1e-6
