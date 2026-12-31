"""A bouncing logo while there is nothing to show."""
import os

import cv2
import numpy as np

from .layout import H, W

LOGO_W, LOGO_H = 140, 84                           # its size, colours and speed [px/s] are those of
LOGO_COLORS = ((80, 80, 255), (255, 200, 80), (120, 255, 120), (80, 220, 255), (255, 120, 220), (80, 150, 255))
LOGO_SPEED = (62.5, 50.0)                          # yuiseki/pi-maplibre-native-slint-touch


def load_logo(path):
    """The logo's shape (LOGO_H, LOGO_W) from the PNG's alpha channel, or a word if there is no such picture."""
    im = cv2.imread(os.path.expanduser(path), cv2.IMREAD_UNCHANGED)
    if im is not None and im.ndim == 3 and im.shape[2] == 4:
        return cv2.resize(im[:, :, 3], (LOGO_W, LOGO_H), interpolation=cv2.INTER_AREA)
    mask = np.zeros((LOGO_H, LOGO_W), np.uint8)
    cv2.putText(mask, "StampFly", (6, LOGO_H // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2, cv2.LINE_AA)
    return mask


class Saver:
    """A bouncing logo after `after` seconds without telemetry, video or touch (0: never)."""

    def __init__(self, after, now, logo="~/images/dvd-logo.png"):
        self.after, self.t_touch, self.mask = after, now, load_logo(logo)
        self._tiles = [(self.mask[..., None] / 255.0 * c).astype(np.uint8) for c in LOGO_COLORS]
        self.x, self.y, (self.vx, self.vy) = 40.0, 40.0, LOGO_SPEED
        self.color, self.t = 0, None

    def touch(self, now):
        self.t_touch = now

    def active(self, now, s):
        return self.after > 0 and now - max(self.t_touch, s.t_telem, s.t_image) >= self.after

    def draw(self, now):
        dt = 0.0 if self.t is None else min(now - self.t, 0.1)
        self.t = now
        v = self.vx, self.vy
        self.x, self.y = self.x + self.vx * dt, self.y + self.vy * dt
        if not 0 <= self.x <= W - LOGO_W:
            self.x, self.vx = (0.0, abs(self.vx)) if self.x < 0 else (float(W - LOGO_W), -abs(self.vx))
        if not 0 <= self.y <= H - LOGO_H:
            self.y, self.vy = (0.0, abs(self.vy)) if self.y < 0 else (float(H - LOGO_H), -abs(self.vy))
        if (self.vx, self.vy) != v:
            self.color = (self.color + 1) % len(LOGO_COLORS)
        im, x, y = np.zeros((H, W, 3), np.uint8), int(self.x), int(self.y)
        im[y:y + LOGO_H, x:x + LOGO_W] = self._tiles[self.color]
        return im
