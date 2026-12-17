"""Landmark smoothing with the One Euro filter.

Why this and not a plain moving average / buffer?
  - A moving average trades jitter for lag *all the time*.
  - The One Euro filter changes its own smoothing strength based on speed:
      hand still  -> very strong smoothing  (skeleton stops shaking)
      hand moving -> weak smoothing         (no laggy drawing)
  Reference: Casiez et al., "1 Euro Filter", CHI 2012.

Tuning (in PIXEL units, which is what tracker.py feeds it):
  min_cutoff  lower  = steadier when still, but more lag when slow.   (0.5 - 2.0, default 0.7)
  beta        higher = less lag when moving fast, but more jitter.    (0.005 - 0.05, default 0.02)
"""
import math
import numpy as np


class OneEuroFilter:
    """Filters an array of shape (N, D) (e.g. 21 landmarks x 3 coords).

    Each landmark gets its own speed estimate, so a still palm can be rock
    steady while a fingertip is moving freely.
    """

    def __init__(self, min_cutoff=0.7, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self._t is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()

        dt = t - self._t
        if dt <= 1e-6:  # duplicate timestamp: nothing new to learn
            return self._x.copy()

        # 1) smoothed velocity per coordinate
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx

        # 2) speed per landmark -> adaptive cutoff per landmark
        speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)

        # 3) smoothed position
        x_hat = a * x + (1.0 - a) * self._x

        self._x, self._dx, self._t = x_hat, dx_hat, t
        return x_hat.copy()
