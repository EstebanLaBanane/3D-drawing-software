"""Read-only 3D brush selection, using exactly what the renderer displays."""
import numpy as np

from gesture_drawing.presentation.spatial_renderer import OCCLUSION_TOLERANCE
from gesture_drawing.presentation.stroke_geometry import rasterize


def visible_ids(ids, positions, calibration, depth, pointer, radius=20, sizes=None, strokes=None):
    """IDs of the stored points whose visible stroke lies under a round brush at `pointer`."""
    if calibration is None or depth is None or not len(ids):
        return ()
    h, w = depth.shape
    pointer = np.asarray(pointer, float)
    if not np.isfinite(pointer).all():
        return ()
    x0, y0 = np.maximum(0, np.floor(pointer - radius).astype(int))
    x1, y1 = np.minimum([w - 1, h - 1], np.ceil(pointer + radius).astype(int))
    if x1 < x0 or y1 < y0:
        return ()
    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    brush = (xx - pointer[0]) ** 2 + (yy - pointer[1]) ** 2 <= radius**2
    # Only the window under the brush is drawn; hidden strokes are never selected.
    nearest, owner, representative = rasterize(positions, calibration, xx.shape, sizes, strokes, (x0, y0))
    real = depth[y0 : y1 + 1, x0 : x1 + 1]
    hidden = np.isfinite(real) & (real > 0) & (real + OCCLUSION_TOLERANCE < nearest)
    shown = np.unique(owner[brush & ~hidden & (owner >= 0)])
    # Points merged for display disappear together with the point that represents them.
    return tuple(ids[i] for i in np.flatnonzero(np.isin(representative, shown)))
