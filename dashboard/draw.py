"""The picture: video with the horizon, state and links, motors, charts."""
import math
import time

import cv2
import numpy as np

from .layout import BAD, BG, CYAN, DIM, GOOD, GRID, H, ORANGE, PANEL, SPAN, STALE, TEXT, VH, VW, W, WARN

LOW_V, WEAK_V = 3.4, 3.75                          # [V] land now; too weak to fly on (docs/sim/gate-state.md)
NO_BATTERY_V = 2.5                                 # the reading on USB power alone is 1.68 V


def text(im, s, x, y, size=0.5, color=TEXT, thick=1, right=False):
    if right:
        x -= cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, thick)[0][0]
    cv2.putText(im, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def battery_color(v):
    return BAD if v < LOW_V else WARN if v < WEAK_V else GOOD


def draw_video(im, s, frame):
    if frame is None:
        im[:VH, :VW] = (26, 23, 20)
        text(im, "NO VIDEO", VW / 2 - 78, VH / 2, 1.0, DIM, 2)
        return
    im[:VH, :VW] = cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA)
    t = s.telem
    if t is not None:                              # the horizon by the vehicle's attitude (roll right, pitch nose up)
        f, (roll, pitch) = 0.75 * 367.6, t.att[:2]
        c = np.array([VW / 2, VH / 2 + f * math.tan(max(-1.0, min(1.0, pitch)))])
        d = np.array([math.cos(roll), -math.sin(roll)])
        for a, b in ((-150, -40), (40, 150)):
            p, q = c + a * d, c + b * d
            ok, p, q = cv2.clipLine((0, 0, VW, VH), tuple(int(v) for v in p), tuple(int(v) for v in q))
            if ok:
                cv2.line(im, p, q, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.line(im, p, q, GOOD, 2, cv2.LINE_AA)
        cv2.drawMarker(im, (VW // 2, VH // 2), TEXT, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)


def draw_side(im, s):
    x0, x1, t = VW + 12, W - 12, s.telem
    if t is None:
        text(im, "NO TELEMETRY", x0, 34, 0.7, DIM, 2)
        text(im, s.bridge, x0, 58, 0.45, DIM)
    else:
        name = t.state_name.replace("_", " ")
        text(im, name, x0, 34, 0.7 if len(name) < 13 else 0.55, WARN if t.armed else GOOD, 2)
        text(im, t.mode_name.replace("_", " "), x0, 58, 0.45, DIM)
        v = t.battery_mv / 1000.0
        text(im, "BATTERY", x0, 92, 0.42, DIM)
        on_usb = v < NO_BATTERY_V
        text(im, "USB" if on_usb else f"{v:.2f} V", x1, 96, 0.75, DIM if on_usb else battery_color(v), 2, right=True)
        cv2.rectangle(im, (x0, 104), (x1, 114), GRID, 1)
        if not on_usb:
            cv2.rectangle(im, (x0 + 1, 105), (x0 + 1 + int((x1 - x0 - 2) * max(0.0, min(1.0, (v - 3.3) / 0.95))), 113), battery_color(v), -1)
        text(im, "HEIGHT", x0, 146, 0.42, DIM)
        text(im, f"{t.tof_bottom_mm / 1000.0:.2f} m", x1, 150, 0.75, CYAN, 2, right=True)
        text(im, "SPEED", x0, 180, 0.42, DIM)
        text(im, f"{math.hypot(*t.vel[:2]):.2f} m/s", x1, 184, 0.6, TEXT, 1, right=True)
        text(im, "ROLL PITCH YAW [deg]", x0, 214, 0.42, DIM)
        text(im, "{:+4d} {:+4d} {:+4d}".format(*(round(math.degrees(a)) for a in t.att)), x1, 236, 0.6, TEXT, 1, right=True)
    cv2.line(im, (x0, 254), (x1, 254), GRID, 1)
    for y, label, value, ok in ((278, "TELEMETRY", f"{s.telem_rate:.0f}/s", s.telem_rate >= 42), (302, "VIDEO", f"{s.fps:.0f} fps", s.fps >= 30),
                                (326, "SIGNAL", "-" if t is None else f"{t.rssi} dBm", t is not None and t.rssi > -70)):
        text(im, label, x0, y, 0.42, DIM)
        text(im, value, x1, y, 0.55, GOOD if ok else BAD, 1, right=True)
    text(im, time.strftime("%H:%M:%S"), x1, 350, 0.45, DIM, right=True)


def draw_motors(im, s):
    """Four bars where the motors sit, seen from above, nose up."""
    text(im, "MOTORS %", 10, VH + 16, 0.4, DIM)
    m = s.telem.motor if s.telem else (0, 0, 0, 0)
    for duty, name, x, y in zip(m, ("FR", "RR", "RL", "FL"), (124, 124, 12, 12), (24, 72, 72, 24)):
        y += VH
        part = max(0.0, min(1.0, duty / 1000.0))
        cv2.rectangle(im, (x, y + 16), (x + 100, y + 30), GRID, 1)
        cv2.rectangle(im, (x + 1, y + 17), (x + 1 + int(98 * part), y + 29), BAD if part > 0.985 else WARN if part > 0.92 else GOOD, -1)
        text(im, name, x, y + 11, 0.4, DIM)
        text(im, f"{100 * part:.0f}", x + 100, y + 11, 0.45, TEXT, right=True)


def draw_chart(im, s, x, w, label, column, lo, hi, color, unit):
    y, h = VH + 22, H - VH - 30
    cv2.rectangle(im, (x, y), (x + w, y + h), PANEL, -1)
    zero = y + h - int(h * (0.0 - lo) / (hi - lo))
    cv2.line(im, (x, zero), (x + w, zero), GRID, 1)
    text(im, label, x, VH + 16, 0.4, DIM)
    text(im, unit, x + w, VH + 16, 0.4, DIM, right=True)
    if len(s.history) > 1:
        a = np.array(s.history)
        px = x + w * (1.0 + (a[:, 0] - s.now) / SPAN)
        py = y + h * (1.0 - (np.clip(a[:, column], lo, hi) - lo) / (hi - lo))
        gaps = np.flatnonzero(np.diff(a[:, 0]) > STALE) + 1                # no line across a loss of the link
        for part in np.split(np.c_[px, py], gaps):
            cv2.polylines(im, [np.clip(part, (x, y), (x + w, y + h)).astype(np.int32)], False, color, 1, cv2.LINE_AA)


def draw(s, frame):
    """The whole screen (H, W, 3) BGR from a Model.snapshot() and the decoded video frame or None."""
    im = np.full((H, W, 3), BG, np.uint8)
    draw_video(im, s, frame)
    draw_side(im, s)
    draw_motors(im, s)
    draw_chart(im, s, 244, 226, "HEIGHT 30 s", 1, 0.0, 1.5, CYAN, "0..1.5 m")
    draw_chart(im, s, 484, 226, "YAW EFFORT 30 s", 2, -1000, 1000, ORANGE, "+-1000")
    return im
