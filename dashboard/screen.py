"""The Linux framebuffer: a picture on the display without a desktop."""
import mmap
import os
import sys
from pathlib import Path

import cv2
import numpy as np


class Framebuffer:
    """/dev/fb0, with the text console cleared and its cursor hidden, which would blink through the picture."""

    def __init__(self, path="/dev/fb0", tty="/dev/tty1"):
        info = Path("/sys/class/graphics") / Path(path).name
        self.w, self.h = (int(v) for v in (info / "virtual_size").read_text().split(","))
        self.bits, self.stride = int((info / "bits_per_pixel").read_text()), int((info / "stride").read_text())
        if self.bits not in (16, 32):
            raise SystemExit(f"{path}: {self.bits} bits per pixel are not supported")
        self.f = open(path, "r+b", buffering=0)
        self.map = mmap.mmap(self.f.fileno(), self.stride * self.h)
        self.mem = np.frombuffer(self.map, np.uint8).reshape(self.h, self.stride)
        self.tty = None
        try:
            self.tty = os.open(tty, os.O_WRONLY | os.O_NOCTTY)
            os.write(self.tty, b"\033[?25l\033[2J\033[H")
        except OSError as e:
            print(f"{tty}: {e}; the console may write over the picture", file=sys.stderr)

    def show(self, im):
        if im.shape[:2] != (self.h, self.w):
            im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA)
        px = cv2.cvtColor(im, cv2.COLOR_BGR2BGR565 if self.bits == 16 else cv2.COLOR_BGR2BGRA)
        n = self.w * self.bits // 8
        self.mem[:, :n] = px.reshape(self.h, n)

    def close(self):
        self.mem[:] = 0
        if self.tty is not None:
            os.write(self.tty, b"\033[?25h")
            os.close(self.tty)
