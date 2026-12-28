"""Sizes and colours of the screen. A display of another size gets the same picture, scaled."""
W, H = 720, 480
VW, VH = 480, 360                                  # the video's part, top left
SPAN = 30.0                                        # [s] of the charts
BG, PANEL, GRID = (18, 16, 14), (34, 30, 26), (70, 62, 54)          # colours are BGR
TEXT, DIM = (235, 235, 230), (150, 145, 138)
GOOD, WARN, BAD = (120, 210, 90), (60, 190, 250), (70, 70, 245)
CYAN, ORANGE = (230, 200, 70), (60, 150, 250)
STALE = 1.0                                        # [s] without news: show it as gone
