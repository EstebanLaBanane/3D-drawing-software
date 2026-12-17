"""3D strokes are displayed as splines; stored points are never changed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.presentation.visible_selection import visible_ids
from gesture_drawing.contracts import Calibration
from gesture_drawing.data.drawing_store import DrawingStore
from gesture_drawing.presentation.spatial_renderer import drawing_layer
from gesture_drawing.presentation.stroke_geometry import catmull_rom

K = Calibration(500, 500, 100, 100)
SHAPE = (200, 200, 3)


def at(u, v, z=1000.):
    return [(u-K.cx)*z/K.fx, (v-K.cy)*z/K.fy, z]


def draw(points, strokes, depth=None, sizes=None):
    points = np.array(points, float)
    return drawing_layer(SHAPE, points, np.full((len(points), 3), 255, np.uint8), K, depth, strokes, sizes)[:, :, 3]


class SplineTest(unittest.TestCase):
    def test_curve_passes_through_the_points_and_bends(self):
        p = np.array([[0, 0, 500], [10, 20, 500], [30, 20, 520], [40, 0, 500.]])
        curve = catmull_rom(p, [8, 8, 8])
        for q in p:
            self.assertLess(np.linalg.norm(curve-q, axis=1).min(), 1e-9)
        self.assertGreater(curve[:, 1].max(), 20.5)  # Straight lines would stop at 20
        line = np.linspace([0, 0, 500], [30, 0, 800], 4)
        np.testing.assert_allclose(catmull_rom(line, [4, 4, 4]), np.linspace(line[0], line[-1], 13), atol=1e-9)

    def test_points_of_a_stroke_are_joined_but_strokes_are_not(self):
        points = [at(30, 100), at(90, 100), at(170, 100)]
        self.assertEqual(draw(points, [[0, 1], [2]])[100, 60], 255)
        self.assertEqual(draw(points, [[0, 1], [2]])[100, 130], 0)
        self.assertEqual(draw(points, None)[100, 60], 0)

    def test_invalid_point_breaks_the_curve(self):
        points = [at(30, 100), [0, 0, -5], at(170, 100)]
        layer = draw(points, [[0, 1, 2]])
        self.assertEqual((layer[100, 30], layer[100, 100], layer[100, 170]), (255, 0, 255))

    def test_occlusion_follows_depth_along_the_curve(self):
        depth = np.full((200, 200), 1000, np.float32)
        layer = draw([at(40, 100, 600), at(160, 100, 1400)], [[0, 1]], depth)
        self.assertEqual((layer[100, 55], layer[100, 145]), (255, 0))

    def test_brush_size_changes_the_curve_width(self):
        points = [at(30, 100), at(170, 100)]
        self.assertGreater((draw(points, [[0, 1]], sizes=[9, 9]) > 0).sum(),
                           2*(draw(points, [[0, 1]], sizes=[3, 3]) > 0).sum())

    def test_eraser_works_between_points_and_on_merged_points(self):
        depth = np.full((200, 200), 2000, np.float32)
        points = np.array([at(20, 100), at(180, 100)])
        erase = lambda p, s, at_: visible_ids(tuple(range(len(p))), p, K, depth, at_, radius=3, strokes=s)
        self.assertEqual(erase(points, [[0, 1]], (70, 100)), (0,))
        self.assertEqual(erase(points, None, (70, 100)), ())
        dense = np.array([at(100+i*.2, 100) for i in range(10)])  # Less than 2 px in total
        self.assertEqual(erase(dense, [list(range(10))], (100, 100)), tuple(range(10)))

    def test_display_does_not_modify_the_store(self):
        store = DrawingStore(3)
        for i in range(50):
            store.add(at(40+i*.5, 100+i % 3), (1, 2, 3))
        store.finish()
        ids, p, c = store.arrays()
        drawing_layer(SHAPE, p, c, K, None, store.stroke_paths(ids))
        self.assertEqual(len(store.records), 50)
        np.testing.assert_array_equal(store.arrays()[1], p)


if __name__ == '__main__':
    unittest.main()
