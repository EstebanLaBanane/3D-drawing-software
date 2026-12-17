"""Metric hand geometry that keeps working closer than the depth sensor can see.

The Astra returns no depth below about 46 cm, and a single pixel next to a finger
returns the wall. Each hand therefore combines two sources:
  * the sensor, read on a small window and accepted only where it fits the hand shape;
  * an ESTIMATE from apparent size: MediaPipe's world landmarks give the hand shape in
    metres, so z = f * real size / size in pixels. The real hand size is a guess until
    the sensor has seen the hand (hold it still at 50-80 cm for about a second); every
    good measurement recalibrates it.
MediaPipe's relative image Z is never used as a distance.
"""
import cv2
import numpy as np

from .one_euro import OneEuroFilter

WINDOW = 3  # Half size (px) of the depth window around a landmark
MIN_RATIO, MAX_RATIO = 0.65, 1.5  # Plausible sensor/model ratio (real hand sizes)
AGREEMENT = 0.12  # Landmarks further than this from the hand's own ratio are outliers
MIN_LANDMARKS = 11  # The sensor must see most of the 21 landmarks
MAX_BEHIND = 150.0  # mm, without a hand shape: reject landmarks far behind the hand
CALIBRATION_RATE = 0.1  # How fast a new measurement updates the hand size
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10),
    (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20),
]  # fmt: skip
PALM = [0, 1, 5, 9, 13, 17]


def sample_near(depth, pixels):
    """Depth of the nearest surface in a small window around each pixel (NaN if none)."""
    out = np.full(len(pixels), np.nan)
    h, w = depth.shape
    for i, (u, v) in enumerate(pixels):
        if not np.isfinite([u, v]).all():
            continue
        x, y = int(round(u)), int(round(v))
        if not (0 <= x < w and 0 <= y < h):
            continue
        roi = depth[max(0, y - WINDOW) : y + WINDOW + 1, max(0, x - WINDOW) : x + WINDOW + 1]
        roi = roi[np.isfinite(roi) & (roi > 0)]
        if len(roi):
            out[i] = np.percentile(roi, 20)
    return out


def model_depth(pixels, world, focal):
    """Depth (mm) of each landmark from the apparent size of the hand, or None."""
    shape = world - world.mean(axis=0)
    image = pixels - pixels.mean(axis=0)
    size_px = np.linalg.norm(image)
    size_mm = np.linalg.norm(shape[:, :2]) * 1000
    if not np.isfinite([size_px, size_mm]).all() or size_px < 1 or size_mm < 1:
        return None
    z = focal * size_mm / size_px + shape[:, 2] * 1000
    return z if (z > 0).all() else None


class HandDepth:
    def __init__(self):
        self.reset()

    def reset(self):
        self.scale = {}  # Left/Right -> real hand size relative to MediaPipe's model
        self.filters = {}  # Track id -> depth smoothing
        self.last = {}  # Track id -> last landmark depths, also used while a hand is held

    def update(self, hands, depth, calibration, t):
        """Return {track id: (21, 3) camera coordinates in mm} for the measured hands."""
        present = {hand.id for hand in hands}
        for state in (self.filters, self.last):
            for key in set(state) - present:
                del state[key]
        out = {}
        if depth is None or calibration is None:
            return out
        k = calibration
        for hand in hands:
            if hand.held:
                continue
            px = np.asarray(hand.landmarks[:, :2], float)
            z = self._depths(hand, px, depth, np.sqrt(k.fx * k.fy))
            if np.isfinite(z).all():
                smooth = self.filters.setdefault(hand.id, OneEuroFilter(min_cutoff=1.0, beta=0.02))
                z = smooth(z[:, None], t)[:, 0]
                self.last[hand.id] = z
            else:
                self.filters.pop(hand.id, None)
                self.last.pop(hand.id, None)
            out[hand.id] = np.column_stack(((px[:, 0] - k.cx) * z / k.fx, (px[:, 1] - k.cy) * z / k.fy, z))
        return out

    def _depths(self, hand, px, depth, focal):
        measured = sample_near(depth, px)
        world = getattr(hand, "world", None)
        # The shape is unsmoothed, so compare it with the unsmoothed pixels.
        model = None if world is None else model_depth(hand.raw_landmarks[:, :2], world, focal)
        if model is None:  # Sensor only
            valid = np.isfinite(measured)
            if valid.sum() < MIN_LANDMARKS:
                return np.full(21, np.nan)
            measured[valid & (measured > np.median(measured[valid]) + MAX_BEHIND)] = np.nan
            return measured
        ratio = measured / model
        plausible = (ratio > MIN_RATIO) & (ratio < MAX_RATIO)  # NaN compares false
        if plausible.sum() >= MIN_LANDMARKS:
            center = np.median(ratio[plausible])
            good = plausible & (np.abs(ratio / center - 1) < AGREEMENT)
            if good.sum() >= MIN_LANDMARKS:  # The sensor sees the hand: recalibrate its size
                center = np.median(ratio[good])
                old = self.scale.get(hand.label)
                self.scale[hand.label] = center if old is None else old + CALIBRATION_RATE * (center - old)
                return np.where(good, measured, model * center)
        return model * self.scale.get(hand.label, 1.0)

    def fill(self, hands, depth):
        """Copy of the depth image where hands too close to be measured become solid.

        Only pixels without a measurement are filled, so real data always wins.
        """
        near = np.full(depth.shape, np.inf, np.float32)  # Nearest hand surface per pixel
        for hand in hands:
            z = self.last.get(hand.id)
            if z is None:
                continue
            px = np.rint(np.clip(hand.landmarks[:, :2], -10000, 10000)).astype(np.int32)
            finger_width = max(3, int(0.2 * np.linalg.norm(px[9] - px[0])))
            for indices in [list(bone) for bone in BONES] + [PALM]:
                mask = np.zeros(depth.shape, np.uint8)
                if indices is PALM:
                    cv2.fillConvexPoly(mask, cv2.convexHull(px[indices]), 1)
                else:
                    a, b = (tuple(map(int, px[i])) for i in indices)
                    cv2.line(mask, a, b, 1, finger_width)
                near[mask > 0] = np.minimum(near[mask > 0], float(z[indices].mean()))
        out = depth.copy()
        take = ~(np.isfinite(depth) & (depth > 0)) & np.isfinite(near)
        out[take] = near[take]
        return out
