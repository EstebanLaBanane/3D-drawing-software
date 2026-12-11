"""Synthetic 21-landmark hands for tests (no camera needed)."""
import numpy as np

_X = {"index": -0.3, "middle": -0.1, "ring": 0.1, "pinky": 0.3}
_START = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
_LEN = [0.4, 0.25, 0.2]


def make_hand(ext, thumb=False, pinch=False):
    """Synthetic 21x3 hand. ext: set of extended finger names."""
    lm = np.zeros((21, 3))
    def d(phi):  # direction in the y-z plane, phi=0 straight up
        return np.array([0.0, -np.cos(phi), np.sin(phi)])
    for f, s in _START.items():
        p = np.array([_X[f], -1.0, 0.0]); lm[s] = p
        phi0, b = (0.0, 0.0) if f in ext else (np.radians(60), np.radians(60))
        for k in range(3):
            p = p + _LEN[k] * d(phi0 + k * b); lm[s + 1 + k] = p
    lm[1:5] = ([[-.30, -.15, 0], [-.55, -.35, 0], [-.75, -.50, 0], [-.92, -.62, 0]] if thumb
               else [[-.30, -.15, 0], [-.45, -.35, 0], [-.35, -.55, 0], [-.18, -.45, 0]])
    if pinch:
        lm[4] = lm[8] + np.array([0.02, 0.03, 0])
    return lm


def rot(lm, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return lm @ (q if np.linalg.det(q) > 0 else -q).T
