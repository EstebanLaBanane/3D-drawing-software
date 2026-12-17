"""Acceptance checks from the specification (IDs in test names, see docs/design)."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from gesture_drawing.application.coordinator import Coordinator
from gesture_drawing.application.transform.engine import TransformSession
from gesture_drawing.application.transform.pose import wheel_pose
from gesture_drawing.contracts import AppCommand, Calibration, CommandKind
from gesture_drawing.data.drawing_store import DrawingStore
from gesture_drawing.integration.rgbd_adapter import reconstruct
from gesture_drawing.presentation.spatial_renderer import composite, drawing_layer


def identity_session(store, dimensions, filter_mode="EMA"):
    return TransformSession(store, (np.zeros(dimensions), np.eye(dimensions)), 0, filter_mode)


class Acceptance(unittest.TestCase):
    def test_AH_01_04_05_06_undo_stroke_and_delete(self):
        store = DrawingStore(2)
        store.undo()  # Empty history: no-op
        store.add([1, 2], (1, 2, 3))
        store.add([3, 4], (4, 5, 6))
        store.finish()
        store.delete([0])
        store.finish()
        store.undo()
        np.testing.assert_array_equal(store.arrays()[1], [[1, 2], [3, 4]])
        self.assertEqual(store.records[0][1], (1, 2, 3))
        store.undo()
        self.assertFalse(store.records)

    def test_TR_01_04_05_06_AH_02_03_rigid_transform_and_undo(self):
        store = DrawingStore(2)
        store.add([5, 2], (1, 2, 3))
        store.finish()
        center = np.array([1.0, 2.0])
        session = TransformSession(store, (center, np.eye(2)), 0, "EMA")
        np.testing.assert_array_equal(session.preview, [[5, 2]])
        quarter_turn = np.array([[0.0, -1.0], [1.0, 0.0]])
        session.update((center + [2, 3], quarter_turn), 10)
        np.testing.assert_allclose(session.preview, [[3, 9]], atol=1e-8)
        session.commit(store)
        self.assertEqual(len(store.history), 2)
        store.undo()
        np.testing.assert_allclose(store.arrays()[1], [[5, 2]], atol=1e-8)

    def test_FIL_01_02_filter_change_waits_for_the_end_of_a_transform(self):
        app = Coordinator()
        app.session = identity_session(app.store, 2)
        app.submit(AppCommand(CommandKind.SET_FILTER_MODE, "ONE_EURO"))
        app.commands()
        self.assertEqual((app.filter_mode, app.pending), ("EMA", "ONE_EURO"))
        app.finish()
        self.assertEqual(app.filter_mode, "ONE_EURO")
        self.assertFalse(app.store.history)

    def test_FIL_03_TR_10_filters_keep_proper_rotations(self):
        for mode in ["EMA", "ONE_EURO"]:
            store = DrawingStore(3)
            store.add([1, 2, 3], (0, 0, 0))
            store.finish()
            session = identity_session(store, 3, mode)
            for i in range(1, 30):
                rotation = Rotation.from_rotvec([0.01 * i, 0.02 * i, 0]).as_matrix()
                session.update((np.ones(3) * i, rotation), i / 60)
                q = session.matrix[:3, :3]
                np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-8)
                self.assertAlmostEqual(np.linalg.det(q), 1)

    def test_OM_03_RG_03_reconstruction_and_invalid_pose(self):
        depth = np.ones((3, 3), np.float32) * 1000
        points = reconstruct([[2, 1], [-1, 0]], depth, Calibration(100, 100, 1, 1))
        np.testing.assert_array_equal(points[0], [10, 0, 1000])
        self.assertTrue(np.isnan(points[1]).all())
        with self.assertRaises(ValueError):
            wheel_pose(np.zeros((21, 2)), np.zeros((21, 2)))

    def test_SV_04_05_06_10_RG_05_occlusion_and_mirror(self):
        points = np.array([[0, 0, 1000], [0, 0, 500], [0, 0, -1.0]])
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
        depth = np.ones((21, 21), np.float32) * 2000
        depth[:, :10] = 100
        layer = drawing_layer((21, 21, 3), points, colors, Calibration(100, 100, 10, 10), depth)
        self.assertEqual(layer[10, 9, 3], 0)  # Hidden by the real surface
        np.testing.assert_array_equal(layer[10, 10], [0, 255, 0, 255])  # Nearest point wins
        mirrored = composite(np.zeros((21, 21, 3), np.uint8), layer)[:, ::-1]
        np.testing.assert_array_equal(mirrored[10, 10], [0, 255, 0])

    def test_OM_05_RG_06_independent_modes(self):
        app = Coordinator(True)
        app.store.add([1, 2], (1, 2, 3))
        app.submit(AppCommand(CommandKind.SET_MODE, "3D"))
        app.commands()
        app.store.add([1, 2, 100], (1, 2, 3))
        app.submit(AppCommand(CommandKind.SET_MODE, "2D"))
        app.commands()
        self.assertEqual(len(app.store.records), 1)
        app.submit(AppCommand(CommandKind.UNDO))
        app.commands()
        self.assertFalse(app.store.records)
        self.assertEqual(len(app.stores["3D"].records), 1)

    def test_TR_07_PAL_02_losing_a_hand_commits_once(self):
        app = Coordinator()
        app.store.add([1, 2], (1, 2, 3))
        app.store.finish()
        app.session = identity_session(app.store, 2)
        app.session.update((np.ones(2), np.eye(2)), 1)
        app.step({}, 2)
        self.assertIsNone(app.session)
        self.assertEqual(len(app.store.history), 2)
        app.step({}, 3)
        self.assertEqual(len(app.store.history), 2)


if __name__ == "__main__":
    unittest.main()
