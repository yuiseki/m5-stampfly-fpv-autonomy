"""Strict JPEG decoding: frames that libjpeg only warns about (truncated, or spliced from two frames, as the XIAO
sent on 2026-12-08 under Wi-Fi back-pressure) are rejected instead of reaching the policy half grey or as a mosaic."""
import cv2
import numpy as np
import pytest

from stampfly_fpv import jpeg_strict

pytestmark = pytest.mark.skipif(not jpeg_strict.available(), reason="libturbojpeg not found")


def _jpeg(seed):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), np.uint8), (0, 0), 3)
    ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    return img, b.tobytes()


def test_a_good_frame_decodes_like_opencv():
    img, b = _jpeg(0)
    out = jpeg_strict.decode_bgr(b)
    ref = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    assert out is not None and out.shape == (480, 640, 3)
    assert np.abs(out.astype(int) - ref.astype(int)).mean() < 2.0


def test_a_truncated_frame_is_rejected_though_opencv_returns_it():
    _, b = _jpeg(1)
    cut = b[: len(b) * 2 // 3] + b"\xff\xd9"     # data missing, but the end marker there, as the XIAO's were
    assert cv2.imdecode(np.frombuffer(cut, np.uint8), cv2.IMREAD_COLOR) is not None
    assert jpeg_strict.decode_bgr(cut) is None


def test_a_frame_spliced_from_two_is_rejected():
    _, a = _jpeg(2)
    _, b = _jpeg(3)
    n = min(len(a), len(b))
    spliced = a[: n // 2] + b[n // 2 + 37:]
    assert jpeg_strict.decode_bgr(spliced) is None


def test_garbage_is_rejected():
    assert jpeg_strict.decode_bgr(b"not a jpeg") is None
