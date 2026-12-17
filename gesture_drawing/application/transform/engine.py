"""One two-palm transform session: preview while active, commit once at the end."""
import numpy as np

from .pose_filter import PoseFilter


class TransformSession:
    def __init__(self, store, pose, t, filter_mode):
        store.finish()
        self.ids, self.original, self.colors = store.arrays()
        self.c0, self.q0 = pose  # Initial wheel center and orientation basis
        self.preview = self.original.copy()
        self.matrix = np.eye(store.dimensions + 1)
        self.filter = PoseFilter(filter_mode, *pose, t)

    def update(self, pose, t):
        """Recompute the preview from the original points, so errors do not accumulate."""
        center, basis = self.filter.update(*pose, t)
        rotation = basis @ self.q0.T
        offset = center - rotation @ self.c0
        self.matrix[:-1, :-1] = rotation
        self.matrix[:-1, -1] = offset
        self.preview = self.original @ rotation.T + offset

    def commit(self, store):
        store.transform(self.ids, self.preview, self.matrix)
