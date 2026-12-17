"""Right hand draws; left hand erases and presses buttons."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing import app as app_module
from gesture_drawing.application.coordinator import Coordinator
from gesture_drawing.contracts import AppCommand, Calibration, CommandKind
from gesture_drawing.application.tracking.gestures import Gesture


def seen(label, x=100., y=200.):
    return (label, False, np.tile([x, y], (21, 1)))


def hand(label, gesture, x, y, held=False):
    points = np.tile([float(x), float(y), 0], (21, 1))
    return SimpleNamespace(id=0 if label == 'Left' else 1, label=label, held=held, gesture=gesture,
                           index_tip=(float(x), float(y)), landmarks=points, raw_landmarks=points)


class CoordinatorRoles(unittest.TestCase):
    def setUp(self):
        self.app = Coordinator()
        self.t = 0

    def step(self, hands, **kw):
        self.t += 1
        self.app.step(hands, self.t, **kw)

    def draw(self):
        for x in (100., 150.):
            self.step({'Right': seen('Pointing', x)})
        self.step({})

    def test_only_right_draws_and_only_left_erases(self):
        self.step({'Left': seen('Pointing')})
        self.assertEqual(len(self.app.store.records), 0)
        self.draw()
        self.assertEqual(len(self.app.store.records), 2)
        self.step({'Right': seen('Erase')})
        self.assertEqual(len(self.app.store.records), 2)
        self.step({'Left': seen('Erase')})
        self.assertEqual(len(self.app.store.records), 1)

    def test_erasing_pauses_drawing_and_stays_one_undo(self):
        self.draw()
        both = lambda x: {'Left': seen('Erase', x), 'Right': seen('Pointing', 400.)}
        self.step(both(100.))
        self.step({'Right': seen('Pointing', 400.)}, held_left=True)  # Left hand lost for one frame
        self.step(both(150.))
        self.step({})
        self.assertEqual(len(self.app.store.records), 0)
        self.assertEqual(len(self.app.store.history), 2)
        self.app.store.undo()
        self.assertEqual(len(self.app.store.records), 2)


class MainLoopRoles(unittest.TestCase):
    def run_app(self, hands, frames, mode='2D', prepare=None):
        app = Coordinator(True)
        if prepare:
            prepare(app)
        source = SimpleNamespace(release=lambda: None, read=lambda: (
            np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 1000, np.float32), Calibration(500, 500, 320, 240)))
        tracker = SimpleNamespace(process=lambda *a: hands, close=lambda: None)
        with patch.object(app_module, 'Coordinator', return_value=app), patch.object(
                app_module, 'HandTracker', return_value=tracker), patch(
                'gesture_drawing.presentation.ui.menu.time.time', side_effect=(i*.1 for i in range(100000)).__next__):
            app_module.main_loop(source, mode, frame_limit=frames, display=False)
        return app

    def test_button_reacts_to_left_hand_only(self):
        # Second button (Red) of the 640 px layout, in unmirrored coordinates.
        x, y = 640-(10+68+10)-34, 35
        app = self.run_app([hand('Left', Gesture.POINT, x, y)], 30)
        self.assertEqual(app.color, (255, 0, 0))
        self.assertFalse(app.store.records)
        app = self.run_app([hand('Right', Gesture.POINT, x, y)], 30)
        self.assertEqual(app.color, (255, 255, 255))
        self.assertFalse(app.store.records)

    def test_3d_eraser_uses_left_hand_only(self):
        def prepare(app):
            app.stores['3D'].add([0, 0, 900], (255, 0, 0))
            app.stores['3D'].finish()
        for label, left in (('Right', 1), ('Left', 0)):
            app = self.run_app([hand(label, Gesture.PEACE, 320, 240)], 2, '3D', prepare)
            self.assertEqual(len(app.stores['3D'].records), left, label)


if __name__ == '__main__':
    unittest.main()
