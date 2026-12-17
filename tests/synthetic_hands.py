"""Test fixtures: synthetic 21-landmark hands and a tracker that needs no MediaPipe."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.application.tracking.tracker import HandTracker  # noqa: E402

_X = {"index": -0.3, "middle": -0.1, "ring": 0.1, "pinky": 0.3}
_START = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
_LEN = [0.4, 0.25, 0.2]


def make_hand(ext, thumb=False, pinch=False):
    """Synthetic 21x3 hand. ext: set of extended finger names."""
    landmarks = np.zeros((21, 3))

    def direction(phi):  # In the y-z plane, phi=0 straight up
        return np.array([0.0, -np.cos(phi), np.sin(phi)])

    for finger, start in _START.items():
        point = np.array([_X[finger], -1.0, 0.0])
        landmarks[start] = point
        phi0, bend = (0.0, 0.0) if finger in ext else (np.radians(60), np.radians(60))
        for k in range(3):
            point = point + _LEN[k] * direction(phi0 + k * bend)
            landmarks[start + 1 + k] = point
    if thumb:
        landmarks[1:5] = [[-0.30, -0.15, 0], [-0.55, -0.35, 0], [-0.75, -0.50, 0], [-0.92, -0.62, 0]]
    else:
        landmarks[1:5] = [[-0.30, -0.15, 0], [-0.45, -0.35, 0], [-0.35, -0.55, 0], [-0.18, -0.45, 0]]
    if pinch:
        landmarks[4] = landmarks[8] + np.array([0.02, 0.03, 0])
    return landmarks


def rot(landmarks, seed):
    """Random proper 3D rotation of a hand."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return landmarks @ (q if np.linalg.det(q) > 0 else -q).T


def bare_tracker(hold_frames=6):
    """HandTracker without __init__: only the pure tracking logic (update) is usable."""
    tracker = object.__new__(HandTracker)
    tracker.hold_frames = hold_frames
    tracker.match_radius = 0.25
    tracker._fkw = dict(min_cutoff=0.7, beta=0.02)
    tracker._confirm = 4
    tracker._tracks, tracker._next_id = {}, 0
    return tracker
