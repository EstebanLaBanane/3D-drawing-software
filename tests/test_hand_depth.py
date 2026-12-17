"""Close-range depth: the Astra returns nothing below about 46 cm."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.app import tracked_observations
from gesture_drawing.application.tracking.hand_depth import HandDepth
from gesture_drawing.contracts import Calibration
from gesture_drawing.presentation.spatial_renderer import drawing_layer
from gesture_drawing.application.tracking.gestures import Gesture
from synthetic_hands import make_hand, rot

K = Calibration(546., 546., 320., 240.)
SHAPE = (480, 640)


def hand_at(z, size=1., ext=('index',), seed=None, hand_id=0, held=False):
    """A hand at z mm. `size` is the real hand size relative to MediaPipe's model."""
    world = make_hand(set(ext))*.09
    if seed is not None:
        world = rot(world, seed)
    world = world-world.mean(axis=0)
    xyz = world*1000*size+[0, 0, z]
    px = np.column_stack((xyz[:, 0]*K.fx/xyz[:, 2]+K.cx, xyz[:, 1]*K.fy/xyz[:, 2]+K.cy, xyz[:, 2]))
    hand = SimpleNamespace(id=hand_id, label='Right', held=held, gesture=Gesture.POINT,
                           landmarks=px, raw_landmarks=px, world=world, index_tip=tuple(px[8, :2]))
    return hand, xyz


def sensor(hand, xyz, background=2500., radius=6):
    """Depth image: hand pixels around each landmark, background elsewhere."""
    depth = np.full(SHAPE, background, np.float32)
    for (u, v), z in sorted(zip(hand.landmarks[:, :2], xyz[:, 2]), key=lambda item: -item[1]):
        u, v = int(round(u)), int(round(v))
        depth[max(0, v-radius):v+radius+1, max(0, u-radius):u+radius+1] = z
    return depth


class HandDepthTest(unittest.TestCase):
    def test_estimates_distance_when_sensor_is_blind(self):
        blind = np.full(SHAPE, np.nan, np.float32)
        for z in (300, 400, 450):
            for seed in (None, 1, 2, 3):
                hand, xyz = hand_at(z, seed=seed)
                got = HandDepth().update([hand], blind, K, 0)[0]
                self.assertLess(abs(got[8, 2]-xyz[8, 2]), .12*z, (z, seed))

    def test_sensor_calibrates_hand_size_then_close_range_uses_it(self):
        tracker = HandDepth()
        for i in range(30):
            hand, xyz = hand_at(700, size=1.2)
            tracker.update([hand], sensor(hand, xyz), K, i/30)
        for i in range(30, 60):
            hand, xyz = hand_at(400, size=1.2)
            got = tracker.update([hand], np.full(SHAPE, np.nan, np.float32), K, i/30)[0]
        self.assertLess(abs(got[8, 2]-xyz[8, 2]), 35)

    def test_fingertip_pixel_on_background_does_not_take_wall_depth(self):
        hand, xyz = hand_at(700)
        depth = sensor(hand, xyz)
        u, v = np.rint(hand.landmarks[8, :2]).astype(int)
        depth[v-8:v+9, u-8:u+9] = 2500
        got = HandDepth().update([hand], depth, K, 0)[0]
        self.assertLess(abs(got[8, 2]-xyz[8, 2]), 60)

    def test_background_seen_around_a_blind_hand_is_ignored(self):
        hand, xyz = hand_at(400)
        for background in (900., 2500.):
            got = HandDepth().update([hand], np.full(SHAPE, background, np.float32), K, 0)[0]
            self.assertLess(abs(got[8, 2]-xyz[8, 2]), 60)

    def test_blind_hand_hides_farther_points_but_not_nearer_ones(self):
        tracker = HandDepth()
        hand, _ = hand_at(400, ext=('index', 'middle', 'ring', 'pinky'))
        blind = np.full(SHAPE, np.nan, np.float32)
        xyz = tracker.update([hand], blind, K, 0)
        filled = tracker.fill([hand], blind)
        palm = xyz[0][[0, 5, 9, 13, 17]].mean(axis=0)
        color = np.array([[255, 255, 255]], np.uint8)
        u, v = int(palm[0]*K.fx/palm[2]+K.cx), int(palm[1]*K.fy/palm[2]+K.cy)
        for scale, alpha in ((2, 0), (.6, 255)):
            layer = drawing_layer((*SHAPE, 3), (palm*scale)[None], color, K, filled)
            self.assertEqual(layer[v, u, 3], alpha)
        self.assertTrue(np.isnan(filled[5, 5]))
        self.assertTrue(np.isnan(blind).all())  # The sensor frame itself is not modified

    def test_measured_pixels_are_never_replaced(self):
        tracker = HandDepth()
        hand, xyz = hand_at(700)
        depth = sensor(hand, xyz)
        tracker.update([hand], depth, K, 0)
        np.testing.assert_array_equal(tracker.fill([hand], depth), depth)

    def test_without_hand_model_uses_sensor_only(self):
        hand, xyz = hand_at(700)
        hand.world = None
        got = HandDepth().update([hand], sensor(hand, xyz), K, 0)[0]
        self.assertLess(abs(got[8, 2]-xyz[8, 2]), 30)
        got = HandDepth().update([hand], np.full(SHAPE, np.nan, np.float32), K, 0)[0]
        self.assertTrue(np.isnan(got).all())

    def test_held_hand_keeps_its_mask_but_gives_no_geometry(self):
        tracker = HandDepth()
        blind = np.full(SHAPE, np.nan, np.float32)
        hand, _ = hand_at(400)
        tracker.update([hand], blind, K, 0)
        hand.held = True
        self.assertEqual(tracker.update([hand], blind, K, .03), {})
        self.assertTrue(np.isfinite(tracker.fill([hand], blind)).any())

    def test_observations_use_the_shared_geometry(self):
        hand, _ = hand_at(400)
        blind = np.full(SHAPE, np.nan, np.float32)
        geometry = HandDepth().update([hand], blind, K, 0)
        seen = tracked_observations([hand], '3D', blind, K, geometry)
        np.testing.assert_array_equal(seen['Right'][2], geometry[0])


if __name__ == '__main__':
    unittest.main()
