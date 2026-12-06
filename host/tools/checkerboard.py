#!/usr/bin/env python3
"""Write a checkerboard to show full screen for the lens calibration (calibrate.py): checkerboard.py <out.png>

10 x 7 squares (9 x 6 inner corners, calibrate.py's default), 1920 x 1080, with a white border so the outer corners
are found. The square size on the screen does not matter: the focal length and distortion come out in pixels.
"""
import sys
import cv2
import numpy as np

COLS, ROWS, SQ, W, H = 10, 7, 140, 1920, 1080
img = np.full((H, W), 255, np.uint8)
x0, y0 = (W - COLS * SQ) // 2, (H - ROWS * SQ) // 2
for r in range(ROWS):
    for c in range(COLS):
        if (r + c) % 2 == 0:
            img[y0 + r * SQ:y0 + (r + 1) * SQ, x0 + c * SQ:x0 + (c + 1) * SQ] = 0
cv2.imwrite(sys.argv[1], img)
