"""Virtual wheel held by two open palms: center and orientation basis."""
import numpy as np

PALM_LANDMARKS = [0, 5, 9, 13, 17]


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-7:
        raise ValueError("Degenerate palm geometry")
    return vector / norm


def wheel_pose(left, right):
    """(center, basis) from both hands' landmarks, 2D (pixels) or 3D (mm).

    The first axis goes from the left palm to the right one. In 3D the average of
    both back-of-hand normals gives the roll around that axis.
    """
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Invalid landmarks/depth")
    left_palm = left[PALM_LANDMARKS].mean(axis=0)
    right_palm = right[PALM_LANDMARKS].mean(axis=0)
    ex = unit(right_palm - left_palm)
    center = (left_palm + right_palm) / 2
    if len(ex) == 2:
        return center, np.column_stack((ex, [-ex[1], ex[0]]))
    # Opposite anatomical order makes left/right dorsal normals consistent.
    left_normal = unit(np.cross(left[5] - left[0], left[17] - left[0]))
    right_normal = -unit(np.cross(right[5] - right[0], right[17] - right[0]))
    normal = unit(left_normal + right_normal)
    ey = unit(np.cross(normal, ex))
    return center, np.column_stack((ex, ey, np.cross(ex, ey)))
