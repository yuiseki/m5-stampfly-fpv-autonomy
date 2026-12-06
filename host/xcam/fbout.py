"""Draw frames straight into a Linux framebuffer (/dev/fb0), for an HDMI screen without X or Wayland (e.g. a Raspberry Pi)."""
import os

import cv2
import numpy as np


def bgr_to_rgb565(img):
    """uint8 BGR (h, w, 3) -> uint16 RGB565 (h, w)."""
    b = img[..., 0].astype(np.uint16)
    g = img[..., 1].astype(np.uint16)
    r = img[..., 2].astype(np.uint16)
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def letterbox(img, width, height):
    """Scale by the largest integer factor that fits (at least 1, shrinking if needed) and centre on black."""
    h, w = img.shape[:2]
    s = min(width // w, height // h)
    if s >= 1:
        out = cv2.resize(img, (w * s, h * s), interpolation=cv2.INTER_NEAREST) if s > 1 else img
    else:
        f = min(width / w, height / h)
        out = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), np.uint8)
    y, x = (height - out.shape[0]) // 2, (width - out.shape[1]) // 2
    canvas[y:y + out.shape[0], x:x + out.shape[1]] = out
    return canvas


class Framebuffer:
    def __init__(self, dev="/dev/fb0"):
        name = os.path.basename(dev)
        sysfs = f"/sys/class/graphics/{name}"
        self.width, self.height = (int(v) for v in open(f"{sysfs}/virtual_size").read().split(","))
        self.bpp = int(open(f"{sysfs}/bits_per_pixel").read())
        self.stride = int(open(f"{sysfs}/stride").read())
        if self.bpp not in (16, 32):
            raise RuntimeError(f"{dev}: {self.bpp} bpp not supported")
        self.fd = os.open(dev, os.O_RDWR)

    def show(self, canvas_bgr):
        if self.bpp == 16:
            px = bgr_to_rgb565(canvas_bgr)
        else:
            px = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2BGRA)
        row = px.reshape(self.height, -1).view(np.uint8)
        if row.shape[1] == self.stride:
            os.pwrite(self.fd, row.tobytes(), 0)
        else:
            for y in range(self.height):
                os.pwrite(self.fd, row[y].tobytes(), y * self.stride)

    def close(self):
        os.close(self.fd)
