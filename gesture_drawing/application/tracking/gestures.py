"""Gesture classification that tolerates noise.

Three layers of protection against flicker:
  1. Rotation-invariant features: finger bend ANGLES and distances normalised
     by palm size. No "is tip.y above pip.y" tests, so tilting/rotating the
     hand or moving closer/further from the camera doesn't change the result.
  2. Hysteresis per finger: two thresholds (enter / leave) so a finger sitting
     right on the boundary can't toggle every frame.
  3. Debouncing: the *published* gesture only changes after the new raw
     gesture has been seen for N consecutive frames.

Input everywhere: `lm`, a float array of shape (21, 3) in any consistent units
(MediaPipe hand landmark order: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle,
13-16 ring, 17-20 pinky; tip = 4, 8, 12, 16, 20).
"""
from enum import Enum
import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")
# (mcp, pip, tip) landmark indices
_FINGER_IDX = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}


class Gesture(str, Enum):
    POINT = "POINT"        # index finger only  -> draw
    PINCH = "PINCH"        # thumb tip touching index tip
    PEACE = "PEACE"        # index + middle
    OPEN = "OPEN"          # all four fingers extended
    FIST = "FIST"          # all curled
    UNKNOWN = "UNKNOWN"    # in-between / transitional


def angle_deg(a, b, c):
    """Angle at point b formed by a-b-c, in degrees (0-180)."""
    v1, v2 = a - b, c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))


class GestureClassifier:
    """Stateful (because of hysteresis) - keep ONE instance per hand."""

    def __init__(self,
                 ext_enter=160.0, ext_leave=140.0,      # finger bend angle (deg)
                 thumb_enter=150.0, thumb_leave=130.0,
                 thumb_dist_enter=0.55, thumb_dist_leave=0.40,  # x palm size
                 pinch_enter=0.30, pinch_leave=0.45):           # x palm size
        self.p = dict(ext_enter=ext_enter, ext_leave=ext_leave,
                      thumb_enter=thumb_enter, thumb_leave=thumb_leave,
                      thumb_dist_enter=thumb_dist_enter,
                      thumb_dist_leave=thumb_dist_leave,
                      pinch_enter=pinch_enter, pinch_leave=pinch_leave)
        self.extended = {f: False for f in FINGERS}
        self.thumb_extended = False
        self.pinching = False

    @staticmethod
    def _hyst(state, value, enter, leave):
        """Schmitt trigger: turn on above `enter`, off below `leave`."""
        return value > leave if state else value > enter

    def update(self, lm):
        lm = np.asarray(lm, dtype=float)
        if lm.shape != (21, 3) or not np.isfinite(lm).all():
            return Gesture.UNKNOWN
        if np.linalg.norm(lm[9] - lm[0]) < 1e-8:
            return Gesture.UNKNOWN
        palm = np.linalg.norm(lm[9] - lm[0]) + 1e-9  # wrist -> middle MCP

        for f in FINGERS:
            mcp, pip, tip = _FINGER_IDX[f]
            ang = angle_deg(lm[mcp], lm[pip], lm[tip])
            self.extended[f] = self._hyst(
                self.extended[f], ang, self.p["ext_enter"], self.p["ext_leave"])

        # Thumb: needs BOTH a straight thumb and the tip away from the palm
        t_ang = angle_deg(lm[2], lm[3], lm[4])
        t_dist = np.linalg.norm(lm[4] - lm[5]) / palm
        straight = self._hyst(self.thumb_extended, t_ang,
                              self.p["thumb_enter"], self.p["thumb_leave"])
        away = self._hyst(self.thumb_extended, t_dist,
                          self.p["thumb_dist_enter"], self.p["thumb_dist_leave"])
        self.thumb_extended = bool(straight and away)

        # Pinch: thumb tip close to index tip (inverted hysteresis: small = on)
        pd = np.linalg.norm(lm[4] - lm[8]) / palm
        self.pinching = (pd < self.p["pinch_leave"]) if self.pinching \
            else (pd < self.p["pinch_enter"])

        return self._decide()

    def _decide(self):
        e = self.extended
        n_ext = sum(e.values())
        if self.pinching:
            return Gesture.PINCH
        if e["index"] and not (e["middle"] or e["ring"] or e["pinky"]):
            return Gesture.POINT          # thumb deliberately ignored
        if e["index"] and e["middle"] and not (e["ring"] or e["pinky"]):
            return Gesture.PEACE
        if n_ext == 4:
            return Gesture.OPEN
        if n_ext == 0:
            return Gesture.FIST
        return Gesture.UNKNOWN


class Debouncer:
    """Publish a gesture only after it has been the raw output N frames in a row.

    UNKNOWN is treated as a brief transition and holds the current label.
    After max_unknown_frames it clears the label so prolonged uncertainty
    cannot keep drawing or transforming indefinitely.
    """

    def __init__(self, confirm_frames=4, initial=Gesture.UNKNOWN, max_unknown_frames=8):
        self.confirm_frames = confirm_frames
        self.max_unknown_frames = max_unknown_frames
        self._unknown_count = 0
        self.current = initial
        self._cand = None
        self._count = 0

    def update(self, raw):
        if raw == Gesture.UNKNOWN:
            self._unknown_count += 1
            self._cand, self._count = None, 0
            # Brief transitions hold the label; prolonged uncertainty lifts the pen.
            if self._unknown_count >= self.max_unknown_frames:
                self.current = Gesture.UNKNOWN
            return self.current
        self._unknown_count = 0
        if raw == self.current:
            self._cand, self._count = None, 0
            return self.current
        if raw == self._cand:
            self._count += 1
        else:
            self._cand, self._count = raw, 1
        if self._count >= self.confirm_frames:
            self.current, self._cand, self._count = raw, None, 0
        return self.current

    def reset(self, to=Gesture.UNKNOWN):
        self.current, self._cand, self._count = to, None, 0
        self._unknown_count = 0
