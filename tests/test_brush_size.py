import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.application.coordinator import Coordinator
from gesture_drawing.presentation.visible_selection import visible_ids
from gesture_drawing.contracts import (AppCommand, CommandKind, Calibration, DEFAULT_BRUSH_SIZE,
                                  MAX_BRUSH_SIZE, MIN_BRUSH_SIZE)
from gesture_drawing.presentation.spatial_renderer import drawing_layer


def painted(layer):
    return int((layer[:, :, 3] > 0).sum())


class BrushSizeCommandTest(unittest.TestCase):
    def test_default_size(self):
        self.assertEqual(Coordinator().brush_size, DEFAULT_BRUSH_SIZE)
        self.assertEqual(Coordinator().get_ui_state().brush_size, DEFAULT_BRUSH_SIZE)

    def test_command_changes_size(self):
        app = Coordinator()
        app.submit(AppCommand(CommandKind.SET_BRUSH_SIZE, 9))
        app.commands()
        self.assertEqual(app.brush_size, 9)
        self.assertEqual(app.diagnostic, '')

    def test_invalid_sizes_are_rejected(self):
        for bad in (0, MAX_BRUSH_SIZE + 1, -3, 2.5, '5', None, True):
            app = Coordinator()
            app.submit(AppCommand(CommandKind.SET_BRUSH_SIZE, bad))
            app.commands()
            self.assertEqual(app.brush_size, DEFAULT_BRUSH_SIZE, bad)
            self.assertNotEqual(app.diagnostic, '', bad)
        for good in (MIN_BRUSH_SIZE, MAX_BRUSH_SIZE):
            app = Coordinator()
            app.submit(AppCommand(CommandKind.SET_BRUSH_SIZE, good))
            app.commands()
            self.assertEqual(app.brush_size, good)

    def test_points_keep_the_size_they_were_drawn_with(self):
        app = Coordinator()
        app.store.add([10, 10], (255, 0, 0), app.brush_size)
        app.store.add([20, 10], (255, 0, 0), app.brush_size)
        app.submit(AppCommand(CommandKind.SET_BRUSH_SIZE, 11))
        app.commands()
        app.store.add([30, 10], (255, 0, 0), app.brush_size)
        app.store.finish()
        ids = app.store.arrays()[0]
        self.assertEqual(list(app.sizes(ids)), [3, 3, 11])

    def test_size_change_starts_a_new_stroke_so_undo_removes_only_the_new_one(self):
        app = Coordinator()
        app.store.add([10, 10], (1, 2, 3), 3)
        app.submit(AppCommand(CommandKind.SET_BRUSH_SIZE, 7))
        app.commands()
        app.store.add([50, 50], (1, 2, 3), 7)
        app.store.finish()
        app.store.undo()
        self.assertEqual(len(app.store.records), 1)

    def test_old_data_without_sizes_uses_the_default(self):
        app = Coordinator()
        app.store.records = {0: (np.array([5.0, 5.0]), (1, 2, 3))}  # As some tests build records directly
        self.assertEqual(list(app.sizes((0,))), [DEFAULT_BRUSH_SIZE])


class BrushSizeRenderTest(unittest.TestCase):
    def test_bigger_2d_stroke_covers_more_pixels(self):
        positions = np.array([[10.0, 40.0], [60.0, 40.0]])
        colors = np.array([[255, 255, 255]] * 2, np.uint8)
        small = drawing_layer((80, 80, 3), positions, colors, strokes=[[0, 1]], sizes=[2, 2])
        big = drawing_layer((80, 80, 3), positions, colors, strokes=[[0, 1]], sizes=[9, 9])
        self.assertGreater(painted(big), 2 * painted(small))

    def test_default_look_is_unchanged_without_sizes(self):
        positions = np.array([[10.0, 40.0], [60.0, 40.0]])
        colors = np.array([[255, 255, 255]] * 2, np.uint8)
        a = drawing_layer((80, 80, 3), positions, colors, strokes=[[0, 1]])
        b = drawing_layer((80, 80, 3), positions, colors, strokes=[[0, 1]], sizes=[DEFAULT_BRUSH_SIZE] * 2)
        np.testing.assert_array_equal(a, b)

    def test_each_stroke_uses_its_own_size(self):
        positions = np.array([[10.0, 20.0], [70.0, 20.0], [10.0, 60.0], [70.0, 60.0]])
        colors = np.array([[255, 255, 255]] * 4, np.uint8)
        layer = drawing_layer((80, 80, 3), positions, colors, strokes=[[0, 1], [2, 3]], sizes=[2, 2, 9, 9])
        top, bottom = painted(layer[:40]), painted(layer[40:])
        self.assertGreater(bottom, 2 * top)

    def test_bigger_3d_point_covers_more_pixels(self):
        k = Calibration(600, 600, 40, 40)
        positions = np.array([[0.0, 0.0, 1000.0]])
        colors = np.array([[255, 255, 255]], np.uint8)
        small = drawing_layer((80, 80, 3), positions, colors, k, None, None, sizes=[3])
        big = drawing_layer((80, 80, 3), positions, colors, k, None, None, sizes=[9])
        self.assertGreater(painted(big), painted(small))

    def test_3d_eraser_reaches_the_edge_of_the_displayed_disk(self):
        k = Calibration(600, 600, 100, 100)
        positions = np.array([[0.0, 0.0, 1000.0]])
        depth = np.full((200, 200), 2000, np.float32)
        colors = np.array([[255, 255, 255]], np.uint8)
        for size in (1, 3, 15):
            layer = drawing_layer((200, 200, 3), positions, colors, k, depth, sizes=[size])
            edge = np.flatnonzero(layer[100, :, 3]).max()
            touch = lambda x: visible_ids((7,), positions, k, depth, (x, 100), radius=2, sizes=[size])
            self.assertEqual(touch(edge + 1), (7,), size)
            self.assertEqual(touch(edge + 5), (), size)


if __name__ == '__main__':
    unittest.main()
