"""Hand tracking core without camera or MediaPipe: filter, gestures and tracker logic."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.application.tracking.gestures import Debouncer, Gesture, GestureClassifier
from gesture_drawing.application.tracking.one_euro import OneEuroFilter
from gesture_drawing.application.tracking.tracker import HandTracker
from synthetic_hands import _X, make_hand, rot

WIDTH = 640
CASES = {
    "POINT": make_hand({"index"}),
    "PEACE": make_hand({"index", "middle"}),
    "OPEN": make_hand(set(_X), thumb=True),
    "FIST": make_hand(set()),
    "PINCH": make_hand({"index"}, pinch=True),
}


def new_tracker(hold_frames=6):
    """HandTracker without __init__, so MediaPipe is not needed."""
    tracker = object.__new__(HandTracker)
    tracker.hold_frames = hold_frames
    tracker.match_radius = 0.25
    tracker._fkw = dict(min_cutoff=0.7, beta=0.02)
    tracker._confirm = 4
    tracker._tracks, tracker._next_id = {}, 0
    return tracker


class GestureTest(unittest.TestCase):
    def test_clean_poses(self):
        for name, landmarks in CASES.items():
            self.assertEqual(GestureClassifier().update(landmarks), Gesture[name], name)
        pointing_thumb_out = make_hand({"index"}, thumb=True)
        self.assertEqual(GestureClassifier().update(pointing_thumb_out), Gesture.POINT)

    def test_rotation_and_scale_invariance(self):
        for name, landmarks in CASES.items():
            for seed in range(5):
                pose = rot(landmarks, seed) * (50 + 30 * seed)
                self.assertEqual(GestureClassifier().update(pose), Gesture[name], (name, seed))

    def test_hysteresis_is_stable_under_wobble(self):
        rng = np.random.default_rng(0)
        classifier, flips, previous = GestureClassifier(), 0, None
        for _ in range(200):
            landmarks = make_hand({"index"}).copy()
            landmarks[8] = landmarks[8] + rng.normal(0, 0.012, 3)
            gesture = classifier.update(landmarks)
            flips += previous is not None and gesture != previous
            previous = gesture
        self.assertLessEqual(flips, 2)

    def test_debouncer(self):
        debouncer = Debouncer(confirm_frames=4, initial=Gesture.POINT)
        sequence = [Gesture.POINT] * 5 + [Gesture.FIST] + [Gesture.POINT] * 3
        sequence += [Gesture.UNKNOWN] * 2 + [Gesture.POINT] * 3
        self.assertTrue(all(debouncer.update(g) == Gesture.POINT for g in sequence))
        debouncer = Debouncer(4, Gesture.POINT)
        out = [debouncer.update(Gesture.FIST) for _ in range(6)]
        self.assertEqual((out[2], out[3]), (Gesture.POINT, Gesture.FIST))


class OneEuroTest(unittest.TestCase):
    def test_static_jitter_is_reduced(self):
        rng = np.random.default_rng(0)
        base = make_hand({"index"}) * 200 + 300
        smooth, raw, filtered = OneEuroFilter(), [], []
        for i in range(300):
            noisy = base + rng.normal(0, 2.0, base.shape)
            raw.append(noisy)
            filtered.append(smooth(noisy, i / 30))
        ratio = np.std(np.array(raw[60:]) - base) / np.std(np.array(filtered[60:]) - base)
        self.assertGreater(ratio, 2.5)

    def test_fast_motion_keeps_low_lag(self):
        rng = np.random.default_rng(0)
        smooth, errors = OneEuroFilter(), []
        for i in range(300):
            x = 300 + 150 * np.sin(2 * np.pi * 0.7 * i / 30)  # ~660 px/s peak
            position = np.array([[x, 200.0, 0.0]])
            out = smooth(position + rng.normal(0, 2.0, position.shape), i / 30)
            errors.append(abs(out[0, 0] - x))
        self.assertLess(np.mean(errors[60:]), 25)


class TrackerTest(unittest.TestCase):
    rng = np.random.default_rng(1)

    def detection(self, offset, label):
        points = make_hand({"index"}) * 150 + np.array([offset[0], offset[1], 0.0])
        return points + self.rng.normal(0, 2.0, points.shape), label, 0.9

    def test_flickering_handedness_keeps_one_id_and_label(self):
        tracker, ids, labels = new_tracker(), set(), []
        for i in range(60):
            label = "Left" if i % 5 == 0 else "Right"  # 20% wrong labels
            hands = tracker.update([self.detection((300, 400), label)], WIDTH, i / 30)
            ids.add(hands[0].id)
            labels.append(hands[0].label)
        self.assertEqual(len(ids), 1)
        self.assertEqual(set(labels[20:]), {"Right"})
        self.assertEqual(hands[0].gesture, Gesture.POINT)

    def test_dropout_hold_then_removal(self):
        tracker = new_tracker(hold_frames=6)
        for i in range(20):
            first = tracker.update([self.detection((300, 400), "Right")], WIDTH, i / 30)
        held = [tracker.update([], WIDTH, (20 + k) / 30) for k in range(6)]
        self.assertTrue(all(len(h) == 1 and h[0].held for h in held))
        self.assertEqual(tracker.update([], WIDTH, 26 / 30), [])
        back = tracker.update([self.detection((300, 400), "Right")], WIDTH, 27 / 30)
        self.assertEqual(len(back), 1)
        self.assertFalse(back[0].held)
        self.assertNotEqual(back[0].id, first[0].id)

    def test_short_dropout_keeps_the_id(self):
        tracker = new_tracker()
        for i in range(20):
            before = tracker.update([self.detection((300, 400), "Right")], WIDTH, i / 30)
        for k in range(3):
            tracker.update([], WIDTH, (20 + k) / 30)
        after = tracker.update([self.detection((302, 401), "Right")], WIDTH, 23 / 30)
        self.assertEqual(after[0].id, before[0].id)

    def test_two_hands_keep_their_ids_when_order_flips(self):
        tracker, previous = new_tracker(), None
        for i in range(40):
            a, b = self.detection((150, 400), "Left"), self.detection((480, 400), "Right")
            hands = tracker.update([a, b] if i % 2 else [b, a], WIDTH, i / 30)
            current = {h.label: h.id for h in hands}
            if previous:
                self.assertEqual(current, previous)
            previous = current
        self.assertEqual(len(hands), 2)

    def test_smoothed_skeleton_wobbles_less(self):
        tracker, raw, smooth = new_tracker(), [], []
        for i in range(120):
            hands = tracker.update([self.detection((300, 400), "Right")], WIDTH, i / 30)
            raw.append(hands[0].raw_landmarks.copy())
            smooth.append(hands[0].landmarks.copy())
        wobble = lambda frames: np.std(np.diff(frames[30:], axis=0))
        self.assertLess(wobble(smooth), 0.6 * wobble(raw))


if __name__ == "__main__":
    unittest.main()
