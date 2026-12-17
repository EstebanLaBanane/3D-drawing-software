"""Camera-independent RGB-D boundary and pixel-to-millimetre reconstruction."""
import numpy as np


def reconstruct(pixels, depth, calibration):
    """(N, 3) camera coordinates in mm from pixels and their depth; NaN where unknown."""
    pixels = np.asarray(pixels, float)
    out = np.full((len(pixels), 3), np.nan)
    if depth is None or calibration is None:
        return out
    k = calibration
    if not np.isfinite([k.fx, k.fy, k.cx, k.cy]).all() or min(k.fx, k.fy) <= 0:
        raise ValueError("Invalid calibration")
    for i, (u, v) in enumerate(pixels):
        if not np.isfinite([u, v]).all():
            continue
        x, y = int(round(u)), int(round(v))
        if 0 <= y < depth.shape[0] and 0 <= x < depth.shape[1]:
            z = float(depth[y, x])
            if np.isfinite(z) and z > 0:
                out[i] = [(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z]
    return out


class AlignedRgbdSource:
    """Validates what a camera provider returns; the provider owns alignment and units.

    read() returns (BGR uint8 image, aligned float32 depth in mm, Calibration), or None.
    """

    def __init__(self, provider):
        self.provider = provider
        # True when the camera already delivers a mirrored image (used for hand labels).
        self.mirrored = getattr(provider, "mirrored", False)

    def read(self):
        data = self.provider.read()
        if data is None:
            return None
        color, depth, calibration = data
        if color.dtype != np.uint8 or depth.dtype != np.float32 or depth.shape != color.shape[:2]:
            raise ValueError("Expected aligned BGR uint8 and float32 depth in mm")
        return color, depth, calibration

    def release(self):
        self.provider.release()
