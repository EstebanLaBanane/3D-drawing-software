"""Displayed shape of strokes, shared by the renderer and the 3D eraser.

Stored points are only read, never modified.
  * 2D strokes are smoothed with Chaikin corner cutting.
  * 3D strokes are centripetal Catmull-Rom splines: a chain of cubic curves through the
    points, without the large oscillations of a single polynomial. The curve is computed
    in mm, then projected with interpolated depth, so occlusion follows it.
"""
import cv2
import numpy as np

from gesture_drawing.contracts import disk_radii

MIN_STEP_PX = 4  # Closer points are merged for display, which hides jitter and saves time
MIN_STEP_DEPTH = 0.03  # ... unless their depth differs by more than this fraction
SEGMENT_PX = 6  # Approximate length of the straight pieces that draw a curve
MAX_PIECES = 24
SUBPIXEL = 16  # OpenCV fixed-point precision (4 fractional bits)


def chaikin(points, iterations=2):
    """Corner cutting for 2D polylines."""
    points = np.asarray(points, dtype=float)
    for _ in range(iterations):
        if len(points) < 3:
            return points
        q = 0.75 * points[:-1] + 0.25 * points[1:]
        r = 0.25 * points[:-1] + 0.75 * points[1:]
        middle = np.empty((len(q) * 2, 2))
        middle[0::2], middle[1::2] = q, r
        points = np.vstack([points[:1], middle, points[-1:]])
    return points


def catmull_rom(points, pieces):
    """Centripetal spline through `points`; pieces[i] samples between points i and i+1."""
    p = np.asarray(points, float)
    if len(p) < 2:
        return p.copy()
    dt = np.maximum(np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1)), 1e-6)[:, None]
    slope = np.diff(p, axis=0) / dt
    tangent = np.empty_like(p)
    tangent[0], tangent[-1] = slope[0], slope[-1]
    tangent[1:-1] = (slope[:-1] * dt[1:] + slope[1:] * dt[:-1]) / (dt[:-1] + dt[1:])
    pieces = np.asarray(pieces)
    i = np.repeat(np.arange(len(pieces)), pieces)
    start = np.repeat(np.cumsum(pieces) - pieces, pieces)
    u = ((np.arange(len(i)) - start) / pieces[i])[:, None]
    # Cubic Hermite basis with tangents scaled to each span
    curve = (
        (2 * u**3 - 3 * u**2 + 1) * p[i]
        + (u**3 - 2 * u**2 + u) * dt[i] * tangent[i]
        + (3 * u**2 - 2 * u**3) * p[i + 1]
        + (u**3 - u**2) * dt[i] * tangent[i + 1]
    )
    return np.vstack((curve, p[-1:]))


def _merge(indices, uv, z, representative):
    """Keep points that are visibly apart; the others are represented by the previous one."""
    kept = []
    for i in indices:
        if kept:
            k = kept[-1]
            close = abs(uv[i][0] - uv[k][0]) < MIN_STEP_PX and abs(uv[i][1] - uv[k][1]) < MIN_STEP_PX
            if close and abs(z[i] - z[k]) < MIN_STEP_DEPTH * z[k]:
                representative[i] = k
                continue
        kept.append(i)
        representative[i] = i
    return kept


def _split_runs(stroke, ok):
    """Parts of a stroke between points that cannot be shown (behind the camera, no depth)."""
    runs, run = [], []
    for i in stroke:
        if ok[i]:
            run.append(i)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return runs


def rasterize(positions, calibration, shape, sizes=None, strokes=None, origin=(0, 0)):
    """Draw strokes into a window of `shape` (h, w) whose top-left pixel is `origin`.

    Returns (depth in mm or inf, index of the point shown or -1, representative), where
    representative[i] is the displayed point that stands for stored point i.
    Without `strokes`, every point is a separate disk.
    """
    h, w = shape
    k = calibration
    n = len(positions)
    zbuffer = np.full((h, w), np.inf, np.float32)
    owner = np.full((h, w), -1, np.int32)
    representative = np.full(n, -1)
    if not n:
        return zbuffer, owner, representative
    valid = np.isfinite(positions).all(axis=1) & (positions[:, 2] > 0)

    def project(p):
        return p[:, :2] / p[:, 2:] * [k.fx, k.fy] + [k.cx, k.cy] - np.asarray(origin)

    uv = np.full((n, 2), np.nan)
    uv[valid] = project(positions[valid])
    pixel_list, z_list, ok = uv.tolist(), positions[:, 2].tolist(), valid.tolist()
    starts, ends, depths, owners = [], [], [], []
    for stroke in [[i] for i in range(n)] if strokes is None else strokes:
        for run in _split_runs(stroke, ok):
            kept = np.array(_merge(run, pixel_list, z_list, representative))
            if len(kept) == 1:  # A single point is a disk
                starts.append(uv[kept])
                ends.append(uv[kept])
                depths.append(positions[kept, 2])
                owners.append(kept)
                continue
            a, b = uv[kept[:-1]], uv[kept[1:]]
            za, zb = positions[kept[:-1], 2], positions[kept[1:], 2]
            # More pieces when depth changes quickly, so occlusion follows the curve.
            length = np.maximum(
                np.linalg.norm(b - a, axis=1) / SEGMENT_PX, np.abs(zb - za) / (0.02 * np.minimum(za, zb))
            )
            pieces = np.clip(np.ceil(np.minimum(length, MAX_PIECES)), 2, MAX_PIECES).astype(int)
            curve = catmull_rom(positions[kept], pieces)
            curve[:, 2] = np.maximum(curve[:, 2], 1)
            line = project(curve)
            span = np.repeat(np.arange(len(pieces)), pieces)
            start = np.repeat(np.cumsum(pieces) - pieces, pieces)
            middle = (np.arange(len(span)) - start + 0.5) / pieces[span]
            starts.append(line[:-1])
            ends.append(line[1:])
            depths.append((curve[:-1, 2] + curve[1:, 2]) / 2)
            owners.append(kept[span + (middle > 0.5)])  # Each piece belongs to its nearest point
    if not starts:
        return zbuffer, owner, representative

    a, b = np.vstack(starts), np.vstack(ends)
    z, who = np.concatenate(depths), np.concatenate(owners)
    radii = disk_radii(z, None if sizes is None else np.asarray(sizes, float)[who])
    low = np.minimum(a, b) - radii[:, None]
    high = np.maximum(a, b) + radii[:, None]
    order = np.flatnonzero((high >= 0).all(axis=1) & (low[:, 0] < w) & (low[:, 1] < h))
    # Paint far to near, so the nearest wins; equal depths keep the first point.
    order = order[np.lexsort((-order, -z[order]))]

    def fixed(x):
        return np.rint(np.clip(x, -30000, 30000) * SUBPIXEL).astype(int).tolist()

    shift = int(np.log2(SUBPIXEL))
    pieces = zip(fixed(a[order]), fixed(b[order]), radii[order].tolist(), z[order].tolist(), who[order].tolist())
    for (ax, ay), (bx, by), radius, depth, index in pieces:
        for image, value in ((zbuffer, depth), (owner, index)):
            if ax == bx and ay == by:
                cv2.circle(image, (ax, ay), int(round(radius * SUBPIXEL)), value, -1, cv2.LINE_8, shift)
            else:
                thickness = max(1, int(round(2 * radius)))
                cv2.line(image, (ax, ay), (bx, by), value, thickness, cv2.LINE_8, shift)
    return zbuffer, owner, representative
