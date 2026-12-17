"""Smoothing of the wheel pose: EMA or One Euro, selectable at runtime."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

EMA_TAU = 0.04  # s
ONE_EURO_MIN_CUTOFF = 1.0  # Hz
ONE_EURO_BETA = np.array([0.01, 0.2])  # Translation per px/s or mm/s, rotation per rad/s


def _angle(basis):
    return np.arctan2(basis[1, 0], basis[0, 0])


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _alpha(cutoff, dt):
    return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))


class PoseFilter:
    def __init__(self, mode, center, basis, timestamp):
        self.mode = mode
        self.c = center.copy()
        self.q = basis.copy()
        self.t = timestamp
        self.raw_c = center.copy()
        self.raw_q = basis.copy()
        self.velocity = np.zeros(2)  # Filtered (translation, angular) speed

    def update(self, c, q, t):
        dt = t - self.t
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Non-monotonic timestamp")
        planar = len(c) == 2
        if planar:
            speed = abs(_wrap(_angle(q) - _angle(self.raw_q))) / dt
        else:
            speed = Rotation.from_matrix(q @ self.raw_q.T).magnitude() / dt
        alpha_c = alpha_q = 1 - np.exp(-dt / EMA_TAU)
        if self.mode == "ONE_EURO":
            measured = np.array([np.linalg.norm(c - self.raw_c) / dt, speed])
            self.velocity += _alpha(ONE_EURO_MIN_CUTOFF, dt) * (measured - self.velocity)
            cutoff = ONE_EURO_MIN_CUTOFF + ONE_EURO_BETA * self.velocity
            alpha_c, alpha_q = _alpha(cutoff, dt)
        self.c += alpha_c * (c - self.c)
        if planar:
            theta = _angle(self.q) + alpha_q * _wrap(_angle(q) - _angle(self.q))
            self.q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        else:
            self.q = Slerp([0, 1], Rotation.from_matrix([self.q, q]))([alpha_q]).as_matrix()[0]
        self.raw_c = c.copy()
        self.raw_q = q.copy()
        self.t = t
        return self.c.copy(), self.q.copy()
