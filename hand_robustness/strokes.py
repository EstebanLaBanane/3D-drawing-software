"""Turn jittery fingertip points into smooth lines instead of dots.

  - add() ignores points closer than `min_step` px to the last one (kills
    micro-jitter when the finger is hovering).
  - end_stroke() lifts the pen, so the next point starts a NEW polyline
    (no ugly line connecting two separate strokes).
  - smoothed() runs Chaikin corner-cutting for display only; the stored raw
    points stay untouched.
"""
import numpy as np


def chaikin(pts, iterations=2):
    pts = np.asarray(pts, dtype=float)
    for _ in range(iterations):
        if len(pts) < 3:
            return pts
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((len(q) * 2, 2))
        mid[0::2], mid[1::2] = q, r
        pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


class StrokeBuilder:
    def __init__(self, min_step=3.0):
        self.min_step = min_step
        self.strokes = []      # list of list[(x, y)]
        self._pen_down = False

    def add(self, xy):
        if not self._pen_down:
            self.strokes.append([])
            self._pen_down = True
        s = self.strokes[-1]
        if not s or np.hypot(xy[0] - s[-1][0], xy[1] - s[-1][1]) >= self.min_step:
            s.append((float(xy[0]), float(xy[1])))

    def end_stroke(self):
        self._pen_down = False

    def clear(self):
        self.strokes, self._pen_down = [], False

    def smoothed(self):
        return [chaikin(s) for s in self.strokes if len(s) >= 2]
