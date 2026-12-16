"""Displayed shape of 3D strokes, shared by the renderer and the eraser.

Stored points are only read. Each stroke is drawn as a centripetal Catmull-Rom spline:
a chain of cubic curves passing through the points, without the large oscillations of a
single polynomial. The curve is computed in mm, then projected.
"""
import cv2
import numpy as np
from extensions.contracts import disk_radii

MIN_STEP_PX = 4      # Display only: closer points are merged, which hides jitter and saves time
MIN_STEP_DEPTH = .03 # ... unless their depth differs by more than this fraction
SEGMENT_PX = 6       # Approximate length of the straight pieces that draw a curve
MAX_PIECES = 24


def catmull_rom(points, pieces):
    """Centripetal spline through `points`; pieces[i] samples between points i and i+1."""
    p = np.asarray(points, float)
    if len(p) < 2: return p.copy()
    dt = np.maximum(np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1)), 1e-6)[:, None]
    slope = np.diff(p, axis=0)/dt
    tangent = np.empty_like(p); tangent[0] = slope[0]; tangent[-1] = slope[-1]
    tangent[1:-1] = (slope[:-1]*dt[1:]+slope[1:]*dt[:-1])/(dt[:-1]+dt[1:])
    pieces = np.asarray(pieces); i = np.repeat(np.arange(len(pieces)), pieces)
    start = np.repeat(np.cumsum(pieces)-pieces, pieces)
    u = ((np.arange(len(i))-start)/pieces[i])[:, None]
    curve = ((2*u**3-3*u**2+1)*p[i]+(u**3-2*u**2+u)*dt[i]*tangent[i]
             +(3*u**2-2*u**3)*p[i+1]+(u**3-u**2)*dt[i]*tangent[i+1])
    return np.vstack((curve, p[-1:]))


def _merge(indices, uv, z, representative):
    """Keep points that are visibly apart; the others are represented by the previous one."""
    kept = []
    for i in indices:
        if kept:
            k = kept[-1]
            if (abs(uv[i][0]-uv[k][0]) < MIN_STEP_PX and abs(uv[i][1]-uv[k][1]) < MIN_STEP_PX
                    and abs(z[i]-z[k]) < MIN_STEP_DEPTH*z[k]):
                representative[i] = k; continue
        kept.append(i); representative[i] = i
    return kept


def rasterize(positions, calibration, shape, sizes=None, strokes=None, origin=(0, 0)):
    """Draw strokes into a window of `shape` (h, w) whose top-left pixel is `origin`.

    Returns (depth in mm or inf, index of the point shown or -1, representative), where
    representative[i] is the displayed point that stands for stored point i.
    Without `strokes`, every point is a separate disk.
    """
    h, w = shape; k = calibration; n = len(positions)
    zbuffer = np.full((h, w), np.inf, np.float32); owner = np.full((h, w), -1, np.int32)
    representative = np.full(n, -1)
    if not n: return zbuffer, owner, representative
    valid = np.isfinite(positions).all(axis=1) & (positions[:, 2] > 0)
    project = lambda p: p[:, :2]/p[:, 2:]*[k.fx, k.fy]+[k.cx, k.cy]-np.asarray(origin)
    uv = np.full((n, 2), np.nan); uv[valid] = project(positions[valid])
    pixel_list = uv.tolist(); z_list = positions[:, 2].tolist(); ok = valid.tolist()
    starts, ends, depths, owners = [], [], [], []
    for stroke in ([[i] for i in range(n)] if strokes is None else strokes):
        run = []; runs = [run]
        for i in stroke:  # A point behind the camera or without depth splits the curve
            if ok[i]: run.append(i)
            elif run: run = []; runs.append(run)
        for run in runs:
            if not run: continue
            kept = np.array(_merge(run, pixel_list, z_list, representative))
            if len(kept) == 1:
                starts.append(uv[kept]); ends.append(uv[kept])
                depths.append(positions[kept, 2]); owners.append(kept); continue
            a, b = uv[kept[:-1]], uv[kept[1:]]
            za, zb = positions[kept[:-1], 2], positions[kept[1:], 2]
            # More pieces when depth changes quickly, so occlusion follows the curve.
            length = np.maximum(np.linalg.norm(b-a, axis=1)/SEGMENT_PX, np.abs(zb-za)/(.02*np.minimum(za, zb)))
            pieces = np.clip(np.ceil(np.minimum(length, MAX_PIECES)), 2, MAX_PIECES).astype(int)
            curve = catmull_rom(positions[kept], pieces)
            curve[:, 2] = np.maximum(curve[:, 2], 1)
            line = project(curve)
            span = np.repeat(np.arange(len(pieces)), pieces)
            middle = (np.arange(len(span))-np.repeat(np.cumsum(pieces)-pieces, pieces)+.5)/pieces[span]
            starts.append(line[:-1]); ends.append(line[1:])
            depths.append((curve[:-1, 2]+curve[1:, 2])/2); owners.append(kept[span+(middle > .5)])
    if not starts: return zbuffer, owner, representative
    a = np.vstack(starts); b = np.vstack(ends); z = np.concatenate(depths); who = np.concatenate(owners)
    radii = disk_radii(z, None if sizes is None else np.asarray(sizes, float)[who])
    low = np.minimum(a, b)-radii[:, None]; high = np.maximum(a, b)+radii[:, None]
    seen = (high >= 0).all(axis=1) & (low[:, 0] < w) & (low[:, 1] < h)
    order = np.flatnonzero(seen)
    # Paint far to near, so the nearest wins; equal depths keep the first point.
    order = order[np.lexsort((-order, -z[order]))]
    fixed = lambda x: np.rint(np.clip(x, -30000, 30000)*16).astype(int).tolist()  # 1/16 px
    for (ax, ay), (bx, by), r, depth, i in zip(fixed(a[order]), fixed(b[order]), radii[order].tolist(),
                                              z[order].tolist(), who[order].tolist()):
        for image, value in ((zbuffer, depth), (owner, i)):
            if ax == bx and ay == by:
                cv2.circle(image, (ax, ay), int(round(r*16)), value, -1, cv2.LINE_8, 4)
            else:
                cv2.line(image, (ax, ay), (bx, by), value, max(1, int(round(2*r))), cv2.LINE_8, 4)
    return zbuffer, owner, representative
