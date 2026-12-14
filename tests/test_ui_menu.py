import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Hand import Finger
from extensions.application.coordinator import Coordinator
from extensions.contracts import CommandKind
from extensions.presentation.ui import menu as menu_module


class MenuTest(unittest.TestCase):
    W, H = 640, 480

    def setUp(self):
        self.clock = [100.0]
        patcher = mock.patch.object(menu_module, 'time', SimpleNamespace(time=lambda: self.clock[0]))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app = Coordinator()
        self.menu = menu_module.build_menu(self.app)
        self.frame = np.zeros((self.H, self.W, 3), np.uint8)
        self.menu.draw_interactibles(self.frame)

    def button(self, name):
        return next(b for b in self.menu.interactibles if b.name == name)

    def finger_on(self, name):
        b = self.button(name)
        x, y = (b.min_x + b.max_x) / 2, (b.min_y + b.max_y) / 2
        return Finger('index', [], SimpleNamespace(x=x / self.W, y=y / self.H))

    def hold(self, name, seconds, step=0.05):
        finger = self.finger_on(name)
        for _ in range(int(round(seconds / step)) + 1):
            self.menu.check_interactions(finger, self.frame)
            self.clock[0] += step

    def move_away(self, seconds=1.0):
        self.menu.check_interactions(None, self.frame)
        self.clock[0] += seconds
        self.menu.check_interactions(None, self.frame)

    def commands(self):
        return [(c.kind, c.payload) for c in self.app.queue]

    def test_buttons_fit_the_frame_and_are_mirrored(self):
        for b in self.menu.interactibles:
            self.assertTrue(0 <= b.min_x < b.max_x <= self.W)
        # Shown left to right as White first, so White is the right-most button before the flip
        self.assertGreater(self.button('White').min_x, self.button('Clear').min_x)

    def test_layout_follows_frame_width(self):
        self.menu.draw_interactibles(np.zeros((400, 1280, 3), np.uint8))
        self.assertLessEqual(max(b.max_x for b in self.menu.interactibles), 1280)
        self.assertGreater(self.button('White').max_x, 1100)

    def test_short_touch_does_nothing(self):
        self.hold('Red', 0.5)
        self.assertEqual(self.commands(), [])

    def test_hold_sets_color_through_the_core(self):
        self.hold('Red', 1.2)
        self.assertEqual(self.commands(), [(CommandKind.SET_COLOR, (255, 0, 0))])
        self.app.commands()
        self.assertEqual(self.app.color, (255, 0, 0))

    def test_button_can_be_used_again_after_leaving(self):
        self.hold('Undo', 1.2)
        self.hold('Undo', 3.0)  # Still on the button: no repeat
        self.assertEqual(len(self.commands()), 1)
        self.move_away()
        self.hold('Undo', 1.2)
        self.assertEqual([k for k, _ in self.commands()], [CommandKind.UNDO] * 2)

    def test_clear_deletes_all_points(self):
        for i in range(5):
            self.app.store.add(np.array([20.0 + 10 * i, 200.0]), (255, 255, 255))
        self.app.store.finish()
        self.hold('Clear', 1.2)
        self.app.commands()
        self.assertEqual(len(self.app.store.records), 0)
        self.assertEqual(self.app.diagnostic, '')

    def test_size_buttons_change_the_brush_through_the_core(self):
        self.hold('Size +', 1.2)
        bigger = self.app.brush_size + menu_module.SIZE_STEP
        self.assertEqual(self.commands(), [(CommandKind.SET_BRUSH_SIZE, bigger)])
        self.app.commands()
        self.assertEqual(self.app.brush_size, bigger)
        self.move_away()
        self.hold('Size -', 1.2)
        self.app.commands()
        self.assertEqual(self.app.brush_size, bigger - menu_module.SIZE_STEP)

    def test_size_stays_inside_limits(self):
        self.app.brush_size = menu_module.MAX_BRUSH_SIZE
        self.hold('Size +', 1.2)
        self.assertEqual(self.commands(), [(CommandKind.SET_BRUSH_SIZE, menu_module.MAX_BRUSH_SIZE)])
        self.app.queue.clear()
        self.move_away()
        self.app.brush_size = menu_module.MIN_BRUSH_SIZE
        self.hold('Size -', 1.2)
        self.assertEqual(self.commands(), [(CommandKind.SET_BRUSH_SIZE, menu_module.MIN_BRUSH_SIZE)])

    def test_preview_shows_color_and_size(self):
        self.app.color = (0, 0, 255)
        self.app.brush_size = 9
        frame = np.zeros((self.H, self.W, 3), np.uint8)
        self.menu.draw_interactibles(frame)
        center = (self.W - 1 - 30, 55 + 20 + 18)
        self.assertEqual(tuple(frame[center[1], center[0]]), (255, 0, 0))  # Blue pen, drawn in BGR

    def test_clear_with_no_points_sends_nothing(self):
        self.hold('Clear', 1.2)
        self.assertEqual(self.commands(), [])

    def test_short_tracking_dropout_does_not_cancel_the_hold(self):
        finger = self.finger_on('Green')
        self.hold('Green', 0.4)
        self.menu.check_interactions(None, self.frame)  # Lost for 0.3 s: inside the grace period
        self.clock[0] += 0.3
        self.menu.check_interactions(None, self.frame)
        self.clock[0] += 0.1
        self.hold('Green', 0.5)
        self.assertEqual(self.commands(), [(CommandKind.SET_COLOR, (0, 200, 0))])

    def test_long_loss_cancels_the_hold(self):
        self.hold('Green', 0.5)
        self.move_away(1.0)
        self.hold('Green', 0.5)
        self.assertEqual(self.commands(), [])

    def test_active_color_is_framed_and_label_is_drawn(self):
        self.app.color = (255, 0, 0)
        frame = np.zeros((self.H, self.W, 3), np.uint8)
        self.menu.draw_interactibles(frame)
        red, white = self.button('Red'), self.button('White')
        edge = frame[int(red.min_y) + 1, int(red.min_x) + 10]
        self.assertEqual(tuple(edge), (0, 255, 255))  # Yellow frame (BGR)
        self.assertNotEqual(tuple(frame[int(white.min_y) + 1, int(white.min_x) + 10]), (0, 255, 255))
        self.assertTrue((frame[int(red.min_y):int(red.max_y), int(red.min_x):int(red.max_x)] == 255).all(axis=2).any())


if __name__ == '__main__':
    unittest.main()
