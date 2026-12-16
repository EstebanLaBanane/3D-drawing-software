"""Read-only 3D brush selection using the renderer's disk, tie and occlusion rules."""
import numpy as np
from extensions.contracts import disk_radii


def visible_ids(ids, positions, calibration, depth, pointer, radius=20, sizes=None):
    if calibration is None or depth is None or not len(ids): return ()
    k = calibration; h, w = depth.shape
    pointer = np.asarray(pointer, float)
    if not np.isfinite(pointer).all(): return ()
    x0, y0 = np.maximum(0, np.floor(pointer-radius).astype(int))
    x1, y1 = np.minimum([w-1, h-1], np.ceil(pointer+radius).astype(int))
    if x1 < x0 or y1 < y0: return ()
    yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
    brush = (xx-pointer[0])**2+(yy-pointer[1])**2 <= radius**2
    valid = np.isfinite(positions).all(axis=1) & (positions[:, 2] > 0)
    index = np.flatnonzero(valid); p = positions[valid]
    if not len(p): return ()
    z = p[:, 2]; uv = p[:, :2]/z[:, None]*[k.fx, k.fy]+[k.cx, k.cy]
    radii = disk_radii(z, None if sizes is None else np.asarray(sizes, float)[valid])
    intersects = (uv[:, 0]+radii >= x0) & (uv[:, 0]-radii <= x1) & (
        uv[:, 1]+radii >= y0) & (uv[:, 1]-radii <= y1)
    index = index[intersects]; uv = uv[intersects]; z = z[intersects]; radii = radii[intersects]
    nearest = np.full(xx.shape, np.inf); winners = np.full(xx.shape, -1, int)
    # Input order breaks equal-depth ties exactly as drawing_layer does. Only ROI
    # pixels are evaluated; invisible points never enter the deletion command.
    for i, center, distance, r in zip(index, uv, z, radii):
        disk = (xx-center[0])**2+(yy-center[1])**2 <= r*r
        take = disk & (distance < nearest)
        nearest[take] = distance; winners[take] = i
    real = depth[y0:y1+1, x0:x1+1]
    hidden = np.isfinite(real) & (real > 0) & (real+10 < nearest)
    selected = np.unique(winners[brush & ~hidden & (winners >= 0)])
    return tuple(ids[i] for i in selected)
