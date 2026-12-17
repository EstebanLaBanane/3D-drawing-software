"""Synthetic benchmark of transform + render only (no capture, tracking or display).

    python tools/benchmark_render.py
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.application.transform.engine import TransformSession  # noqa: E402
from gesture_drawing.contracts import Calibration  # noqa: E402
from gesture_drawing.data.drawing_store import DrawingStore  # noqa: E402
from gesture_drawing.presentation.spatial_renderer import drawing_layer  # noqa: E402

POINTS, WARMUP, MEASURED = 10000, 5, 30
SHAPE = (480, 840, 3)


def run(dimensions, filter_mode, rng):
    store = DrawingStore(dimensions)
    if dimensions == 2:
        points = rng.uniform([0, 0], [840, 480], (POINTS, 2))
    else:
        points = rng.uniform([-400, -200, 500], [400, 200, 2000], (POINTS, 3))
    store.records = {i: (p, (255, 255, 255)) for i, p in enumerate(points)}
    session = TransformSession(store, (np.zeros(dimensions), np.eye(dimensions)), 0, filter_mode)
    samples = []
    for i in range(WARMUP + MEASURED):
        start = time.perf_counter()
        session.update((np.ones(dimensions) * i, np.eye(dimensions)), (i + 1) / 60)
        drawing_layer(SHAPE, session.preview, session.colors, Calibration(600, 600, 420, 240))
        if i >= WARMUP:
            samples.append(time.perf_counter() - start)
    return {
        "dimensions": dimensions,
        "filter": filter_mode,
        "points": POINTS,
        "mean_fps": 1 / np.mean(samples),
        "p95_ms": np.percentile(samples, 95) * 1000,
    }


def main():
    rng = np.random.default_rng(42)
    results = [run(d, f, rng) for d in (2, 3) for f in ("EMA", "ONE_EURO")]
    scope = f"synthetic transform + render only; {MEASURED} measured frames"
    print(json.dumps({"platform": platform.platform(), "scope": scope, "results": results}, indent=2))


if __name__ == "__main__":
    main()
