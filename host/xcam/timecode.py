"""Optical time code for clock-independent latency measurement.

The receiver machine shows a pattern on its own display: four ArUco markers at the corners and
NBITS cells encoding (CLOCK_MONOTONIC in ms) mod 2^NBITS as a Gray code (a frame that catches the
display mid-update is then off by at most one code step, not by an arbitrary amount).
The camera films the display; decoding the code from a received frame gives the display time on
the same clock as the receive/decode timestamps.

Measured = t_decoded - t_code, which includes display latency (scan-out + panel response) and the
camera exposure. It is an upper bound on transport latency, not equal to the VSYNC-based e2e.
"""
import cv2
import numpy as np

NBITS = 16
COLS, ROWS = 8, 2
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_IDS = (0, 1, 2, 3)  # TL, TR, BR, BL
# pattern geometry in a W x H canvas (fractions); cells live inside the marker rectangle
W, H = 1280, 720


def gray(n):
    return n ^ (n >> 1)


def ungray(g):
    n = 0
    while g:
        n ^= g
        g >>= 1
    return n


def _cell_rects():
    x0, x1, y0, y1 = 0.22 * W, 0.78 * W, 0.30 * H, 0.70 * H
    cw, ch = (x1 - x0) / COLS, (y1 - y0) / ROWS
    return [(x0 + c * cw, y0 + r * ch, cw, ch) for r in range(ROWS) for c in range(COLS)]


MARKER_SIZE = 150
MARKER_POS = [(20, 20), (W - 20 - MARKER_SIZE, 20), (W - 20 - MARKER_SIZE, H - 20 - MARKER_SIZE), (20, H - 20 - MARKER_SIZE)]


def base_canvas():
    img = np.full((H, W), 255, np.uint8)
    for mid, (x, y) in zip(MARKER_IDS, MARKER_POS):
        img[y:y + MARKER_SIZE, x:x + MARKER_SIZE] = cv2.aruco.generateImageMarker(ARUCO, mid, MARKER_SIZE)
    return img


def render(code_ms, base=None):
    img = base_canvas() if base is None else base.copy()
    g = gray(code_ms % (1 << NBITS))
    for i, (x, y, cw, ch) in enumerate(_cell_rects()):
        bit = (g >> (NBITS - 1 - i)) & 1
        m = 6
        cv2.rectangle(img, (int(x + m), int(y + m)), (int(x + cw - m), int(y + ch - m)), 0 if bit else 255, -1)
        cv2.rectangle(img, (int(x + m), int(y + m)), (int(x + cw - m), int(y + ch - m)), 128, 2)
    return img


DETECTOR = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())


def decode(gray_img):
    """-> code (int, ms mod 2^NBITS) or None. Needs all four markers."""
    corners, ids, _ = DETECTOR.detectMarkers(gray_img)
    if ids is None:
        return None
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    if not all(m in found for m in MARKER_IDS):
        return None
    src, dst = [], []
    for mid, (x, y) in zip(MARKER_IDS, MARKER_POS):
        s = MARKER_SIZE
        dst += [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
        src += list(found[mid])
    Hm, _ = cv2.findHomography(np.float32(src), np.float32(dst))
    if Hm is None:
        return None
    warped = cv2.warpPerspective(gray_img, Hm, (W, H))
    vals = []
    for (x, y, cw, ch) in _cell_rects():
        cx0, cy0 = int(x + cw * 0.3), int(y + ch * 0.3)
        vals.append(float(warped[cy0:int(y + ch * 0.7), cx0:int(x + cw * 0.7)].mean()))
    white = float(np.median(warped[int(0.05 * H):int(0.15 * H), int(0.4 * W):int(0.6 * W)]))
    black_ref = min(vals)
    thr = (white + black_ref) / 2 if white - black_ref > 40 else white / 2
    g = 0
    for v in vals:
        g = (g << 1) | (1 if v < thr else 0)
    return ungray(g)


def unwrap_to(code, ref_ms):
    """Choose the absolute ms value congruent to code (mod 2^NBITS) nearest below/around ref_ms."""
    m = 1 << NBITS
    base = ref_ms - (ref_ms % m) + code
    if base > ref_ms + m // 2:
        base -= m
    elif base < ref_ms - m // 2:
        base += m
    return base
