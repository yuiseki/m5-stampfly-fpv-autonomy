"""Host-side unit tests: python3 -m pytest host/tests -q"""
import os, socket, struct, sys, threading, time
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam import rtpjpeg, timecode  # noqa: E402
from xcam.control import fit_clock  # noqa: E402
from xcam.proto import HDR, PF_JPEG  # noqa: E402
from xcam.receivers import LatestSlot, UdpXcReceiver  # noqa: E402


# ---------------------------------------------------------------- clock fit
def test_fit_clock_recovers_offset_and_drift():
    rng = np.random.default_rng(0)
    a_true, b_true = 1000.0 * (1 - 6e-6), 5e12  # host_ns = a*dev_us + b
    S = []
    for i in range(400):
        dev_mid = 1e6 + i * 1e5
        host_mid = a_true * dev_mid + b_true
        rtt = 3e6 + (rng.exponential(5e6) if rng.random() < 0.7 else 0)  # ns, many congested samples
        asym = rng.uniform(-0.5, 0.5) * 0.2 * rtt  # unknown path asymmetry
        proc = 50.0  # device processing us
        t1, t4 = host_mid - rtt / 2 + asym, host_mid + rtt / 2 + asym
        t2, t3 = dev_mid - proc / 2, dev_mid + proc / 2
        S.append((t1, t2, t3, t4))
    r = fit_clock(S)
    err = abs((r["a"] * 2e7 + r["b"]) - (a_true * 2e7 + b_true)) / 1e3  # us at dev=20 s
    assert err <= r["bound_us"]
    assert abs(r["drift_ppm"] - (-6)) < 1


# ---------------------------------------------------------------- RTP/JPEG headers
def _split_jpeg(b):
    """Return (type, w, h, lqt, cqt, scan) from a baseline JPEG made by libjpeg."""
    i, qt, typ = 2, {}, None
    while True:
        mk, L = b[i + 1], (b[i + 2] << 8) | b[i + 3]
        seg = b[i + 4:i + 2 + L]
        if mk == 0xDB:
            k = 0
            while k < len(seg):
                qt[seg[k] & 15] = seg[k + 1:k + 65]
                k += 65
        elif mk == 0xC0:
            h, w = (seg[1] << 8) | seg[2], (seg[3] << 8) | seg[4]
            typ = {0x21: 0, 0x22: 1}[seg[7]]
        elif mk == 0xDA:
            start = i + 2 + L
            return typ, w, h, bytes(qt[0]), bytes(qt[1]), b[start:b.rindex(b"\xff\xd9")]
        i += 2 + L


@pytest.mark.parametrize("sampling", [cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422])
def test_rtp_jpeg_header_rebuild_decodes_identically(sampling):
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (7, 7), 2)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling])
    b = enc.tobytes()
    typ, w, h, lqt, cqt, scan = _split_jpeg(b)
    rebuilt = rtpjpeg.make_headers(typ, w, h, lqt, cqt) + scan + b"\xff\xd9"
    a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    r = cv2.imdecode(np.frombuffer(rebuilt, np.uint8), cv2.IMREAD_COLOR)
    assert r is not None and np.array_equal(a, r)


def test_rtp_parse_packet_with_extension():
    ext = bytes([0xBE, 0xDE, 0, 5, (1 << 4) | 7]) + struct.pack("<Q", 123456789) + bytes([(2 << 4) | 3]) + \
        struct.pack("<I", 42) + bytes([(3 << 4) | 3]) + struct.pack("<I", 777) + b"\0"
    jh = bytes([0, 0, 0, 0, 1, 255, 40, 30])
    qh = bytes([0, 0, 0, 128]) + bytes(range(128))
    p = bytes([0x90, 26 | 0x80, 0, 7, 0, 0, 1, 0, 1, 2, 3, 4]) + ext + jh + qh + b"DATA"
    r = rtpjpeg.parse_packet(p)
    assert r["marker"] == 1 and r["seq"] == 7 and r["w"] == 320 and r["h"] == 240 and r["type"] == 1
    assert int.from_bytes(r["ext"][1], "little") == 123456789 and int.from_bytes(r["ext"][2], "little") == 42
    assert r["qt"] == bytes(range(128)) and bytes(r["payload"]) == b"DATA"


# ---------------------------------------------------------------- UDP chunk reassembly
def _chunks(fid, payload, size=100):
    n = (len(payload) + size - 1) // size
    for i in range(n):
        d = payload[i * size:(i + 1) * size]
        yield HDR.pack(b"XC", 1, PF_JPEG, fid, i, n, len(payload), 320, 240, i * size, 1000 + fid, 1, 2, 3) + d


def test_udpc_reassembly_drops_incomplete_and_keeps_fresh():
    rx = UdpXcReceiver("127.0.0.1", 0, rcvbuf=0, frame_timeout_ms=100)
    port = rx.sock.getsockname()[1]
    got, events = [], []
    stop = threading.Event()
    th = threading.Thread(target=rx.run, args=(stop, got.append, events.append), daemon=True)
    th.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    f0, f1, f2 = os.urandom(1000), os.urandom(950), os.urandom(500)
    c0 = list(_chunks(0, f0)); c1 = list(_chunks(1, f1)); c2 = list(_chunks(2, f2))
    for p in c0[:-1]:              # frame 0 misses its last chunk
        tx.sendto(p, ("127.0.0.1", port))
    for p in reversed(c1):         # frame 1 arrives complete but reordered
        tx.sendto(p, ("127.0.0.1", port))
    tx.sendto(c0[-1], ("127.0.0.1", port))   # late chunk of the superseded frame 0
    for p in c2:
        tx.sendto(p, ("127.0.0.1", port))
    time.sleep(0.4)
    stop.set(); th.join(1)
    assert [f.frame_id for f in got] == [1, 2]
    assert got[0].data == f1 and got[1].data == f2
    inc = [e for e in events if e["ev"] == "incomplete"]
    assert len(inc) == 1 and inc[0]["frame_id"] == 0 and inc[0]["reason"] == "superseded"


def _stream_chunks(fid, payload, size=100):
    """UDPS: the sender does not know the frame size until the end; only the last datagram carries
    chunk_cnt and frame_size, the others have both set to 0."""
    n = (len(payload) + size - 1) // size
    for i in range(n):
        d = payload[i * size:(i + 1) * size]
        last = i == n - 1
        yield HDR.pack(b"XC", 1, PF_JPEG, fid, i, n if last else 0, len(payload) if last else 0, 320, 240,
                       i * size, 1000 + fid, 1, 2, 3) + d


def test_udps_reassembly_with_unknown_size_until_last():
    rx = UdpXcReceiver("127.0.0.1", 0, rcvbuf=0, frame_timeout_ms=100)
    port = rx.sock.getsockname()[1]
    got, events = [], []
    stop = threading.Event()
    th = threading.Thread(target=rx.run, args=(stop, got.append, events.append), daemon=True)
    th.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    f0, f1, f2 = os.urandom(1000), os.urandom(950), os.urandom(430)
    c0 = list(_stream_chunks(0, f0)); c1 = list(_stream_chunks(1, f1)); c2 = list(_stream_chunks(2, f2))
    for p in c0[:3] + c0[4:]:      # frame 0 loses a middle chunk (its last one does arrive)
        tx.sendto(p, ("127.0.0.1", port))
    for p in [c1[-1]] + c1[:-1]:   # frame 1: the last datagram (with the size) arrives first
        tx.sendto(p, ("127.0.0.1", port))
    for p in c2:
        tx.sendto(p, ("127.0.0.1", port))
    time.sleep(0.4)
    stop.set(); th.join(1)
    assert [f.frame_id for f in got] == [1, 2]
    assert got[0].data == f1 and got[1].data == f2
    assert got[0].n_pkts == len(c1)
    inc = [e for e in events if e["ev"] == "incomplete"]
    assert len(inc) == 1 and inc[0]["frame_id"] == 0 and inc[0]["expected"] == len(c0)


def test_latest_slot_overwrites():
    s = LatestSlot()
    for i in range(5):
        s.put(i)
    assert s.get(0.01) == 4 and s.overwritten == 4 and s.get(0.01) is None


# ---------------------------------------------------------------- optical time code
@pytest.mark.parametrize("code", [0, 1, 777, 32767, 65535, 40001])
def test_timecode_roundtrip_through_camera_like_degradation(code):
    img = timecode.render(code)
    h, w = img.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[30, 25], [300, 10], [310, 230], [15, 215]])  # oblique view into a 320x240 frame
    M = cv2.getPerspectiveTransform(src, dst)
    cam = cv2.warpPerspective(img, M, (320, 240), borderValue=90)
    cam = cv2.GaussianBlur(cam, (3, 3), 0.8)
    ok, enc = cv2.imencode(".jpg", cam, [cv2.IMWRITE_JPEG_QUALITY, 40])
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    assert timecode.decode(dec) == code


def test_timecode_unwrap():
    m = 1 << timecode.NBITS
    assert timecode.unwrap_to(100, 5 * m + 150) == 5 * m + 100
    assert timecode.unwrap_to(m - 10, 5 * m + 20) == 5 * m - 10


# ---------------------------------------------------------------- framebuffer output
def test_bgr_to_rgb565_packs_channels():
    from xcam.fbout import bgr_to_rgb565
    px = np.array([[[0, 0, 255], [0, 255, 0], [255, 0, 0], [255, 255, 255], [0, 0, 0]]], np.uint8)  # BGR
    out = bgr_to_rgb565(px)
    assert out.dtype == np.uint16 and out.tolist() == [[0xF800, 0x07E0, 0x001F, 0xFFFF, 0x0000]]


def test_letterbox_centres_and_scales_by_integer():
    from xcam.fbout import letterbox
    img = np.full((240, 320, 3), 200, np.uint8)
    canvas = letterbox(img, 720, 480)
    assert canvas.shape == (480, 720, 3)
    assert (canvas[:, 40:680] == 200).all() and (canvas[:, :40] == 0).all() and (canvas[:, 680:] == 0).all()
