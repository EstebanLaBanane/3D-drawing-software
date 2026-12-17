"""Tracker output feeding the coordinator: identities, debounce, dropouts and strokes."""
import unittest

import numpy as np

from gesture_drawing.app import tracked_observations
from gesture_drawing.application.coordinator import Coordinator
from gesture_drawing.application.tracking.gestures import Debouncer, Gesture
from gesture_drawing.application.tracking.tracker import HandState
from gesture_drawing.application.transform.engine import TransformSession
from gesture_drawing.presentation.spatial_renderer import drawing_layer
from synthetic_hands import bare_tracker, make_hand

WIDTH = 840
WHITE = (255, 255, 255)


def pointing_hand():
    points = make_hand({"index"}) * 150 + [300, 300, 0]
    return HandState(0, "Right", points, points, Gesture.POINT, Gesture.POINT, False, 0)


class RobustIntegration(unittest.TestCase):
    def test_tracker_order_voting_and_dropout(self):
        tracker, ids = bare_tracker(), None
        for i in range(25):
            left = make_hand({"index"}) * 100 + [100, 300, 0]
            right = left + [400, 0, 0]
            detections = [(left, "Left", 0.9), (right, "Left" if i % 5 == 0 else "Right", 0.9)]
            hands = tracker.update(detections if i % 2 else detections[::-1], WIDTH, i / 30)
            if i > 15:
                current = {h.label: h.id for h in hands}
                if ids is not None:
                    self.assertEqual(ids, current)
                ids = current
        self.assertEqual(set(ids), {"Left", "Right"})
        held = tracker.update([], WIDTH, 1)
        self.assertTrue(all(h.held for h in held))
        self.assertEqual(tracked_observations(held, "2D"), {})
        for i in range(6):
            held = tracker.update([], WIDTH, 1 + (i + 1) / 30)
        self.assertEqual(held, [])

    def test_four_frame_debounce_no_second_delay(self):
        tracker, app = bare_tracker(), Coordinator()
        for i in range(4):
            points = make_hand({"index"}) * 150 + [300, 300, 0]
            hands = tracker.update([(points, "Right", 0.9)], WIDTH, i / 30)
            app.step(tracked_observations(hands, "2D"), i / 30)
            self.assertEqual(len(app.store.records), int(i == 3))

    def test_dropout_preserves_stroke_but_commits_transform(self):
        app = Coordinator()
        tip = pointing_hand().landmarks[:, :2]
        app.step({"Right": ("Pointing", False, tip)}, 0)
        app.step({}, 1, held_right=True)
        self.assertIsNotNone(app.store.pending)
        self.assertEqual(len(app.store.records), 1)
        app.step({"Right": ("Pointing", False, tip + [10, 0])}, 2)
        app.step({}, 3)
        self.assertEqual(len(app.store.history), 1)
        app.store.undo()
        self.assertFalse(app.store.records)
        app.session = TransformSession(app.store, (np.zeros(2), np.eye(2)), 4, "EMA")
        app.step({}, 5, held_right=True)
        self.assertIsNone(app.session)

    def test_stroke_render_and_erase_gap(self):
        store = Coordinator().store
        for point in [[10, 10], [11, 10], [30, 10], [50, 10]]:
            store.add(point, WHITE)
        store.finish()
        self.assertEqual(len(store.records), 3)  # [11, 10] is closer than the minimum step
        store.add([70, 10], WHITE)
        store.finish()
        ids, points, colors = store.arrays()
        layer = drawing_layer((90, 90, 3), points, colors, strokes=store.stroke_paths(ids))
        self.assertGreater(layer[10, 20, 3], 0)
        self.assertEqual(layer[10, 60, 3], 0)  # Separate strokes are not joined
        store.delete([1])
        store.finish()
        ids, points, colors = store.arrays()
        layer = drawing_layer((90, 90, 3), points, colors, strokes=store.stroke_paths(ids))
        self.assertEqual(layer[10, 30, 3], 0)  # The erased gap stays open
        store.undo()
        self.assertEqual(len(store.records), 4)

    def test_unknown_does_not_draw_forever(self):
        debouncer = Debouncer(initial=Gesture.POINT)
        self.assertEqual(debouncer.update(Gesture.UNKNOWN), Gesture.POINT)
        for _ in range(8):
            debouncer.update(Gesture.UNKNOWN)
        self.assertEqual(debouncer.current, Gesture.UNKNOWN)

    def test_invalid_detection(self):
        self.assertEqual(bare_tracker().update([(np.full((21, 3), np.nan), "Right", 1)], WIDTH, 0), [])
        with self.assertRaises(ValueError):
            bare_tracker().update([], WIDTH, float("nan"))


if __name__ == "__main__":
    unittest.main()
