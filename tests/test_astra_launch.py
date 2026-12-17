"""Astra launch options, OpenNI frame decoding, RGB-D pairing and 3D editing."""
import ctypes as C
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gesture_drawing import app as app_module
from gesture_drawing.application.coordinator import Coordinator
from gesture_drawing.application.transform.engine import TransformSession
from gesture_drawing.application.transform.pose import wheel_pose
from gesture_drawing.contracts import AppCommand, Calibration, CommandKind
from gesture_drawing.integration.astra_openni import Frame, VideoMode, decode_frame, load_sdk
from gesture_drawing.integration.launch import open_source, parse_options
from gesture_drawing.integration.rgbd_adapter import AlignedRgbdSource
from gesture_drawing.presentation.ui.controls import Controls
from gesture_drawing.presentation.visible_selection import visible_ids
from gesture_drawing.application.tracking.gestures import Gesture


class AstraIntegration(TestCase):
    def test_main_loop_mode_switch_skips_old_geometry_and_releases_camera(self):
        app = Coordinator(True)
        source = SimpleNamespace(read=lambda: (np.zeros((480, 640, 3), np.uint8),
            np.full((480, 640), 1000, np.float32), Calibration(500, 500, 320, 240)),
            release=lambda: None)
        points = np.tile([300., 240, 0], (21, 1))
        hand = SimpleNamespace(held=False, label='Right', id=0, gesture=Gesture.POINT,
                               index_tip=(300., 240.), landmarks=points)
        frames = []
        def process(*args):
            # Switch mode during frames 1 and 3, after the first command check of the frame.
            frames.append(1)
            if len(frames) in (1, 3):
                app.submit(AppCommand(CommandKind.SET_MODE, '3D' if len(frames) == 1 else '2D'))
            return [hand]
        tracker = SimpleNamespace(process=process, close=lambda: None)
        with patch.object(app_module, 'Coordinator', return_value=app), patch.object(
                app_module, 'HandTracker', return_value=tracker), patch.object(
                source, 'release') as release, patch.object(tracker, 'close') as close:
            result = app_module.main_loop(source, frame_limit=4, display=False)
            self.assertEqual(result['frames'], 4)
            release.assert_called_once()
            close.assert_called_once()
        np.testing.assert_array_equal(app.stores['2D'].arrays()[1], [[300, 240]])
        np.testing.assert_allclose(app.stores['3D'].arrays()[1], [[-40, 0, 1000]], atol=1e-9)

    def test_depth_buffer_padding_units_invalid_and_ownership(self):
        buffer = (C.c_uint16 * 6)(10000, 0, 999, 20000, 30000, 999)
        frame = Frame(dataSize=12, data=C.addressof(buffer), width=2, height=2,
                      videoMode=VideoMode(101, 2, 2, 30), stride=6)
        depth = decode_frame(frame)
        np.testing.assert_array_equal(depth, [[1000, np.nan], [2000, 3000]])
        buffer[0] = 1
        self.assertEqual(depth[0, 0], 1000)
        frame.stride = 2
        with self.assertRaises(RuntimeError):
            decode_frame(frame)

    def test_rgb_to_bgr_with_padding(self):
        buffer = (C.c_ubyte * 8)(255, 0, 0, 0, 0, 255, 99, 99)
        frame = Frame(dataSize=8, data=C.addressof(buffer), width=2, height=1,
                      videoMode=VideoMode(200, 2, 1, 30), stride=8)
        np.testing.assert_array_equal(decode_frame(frame), [[[0, 0, 255], [255, 0, 0]]])

    def test_mirrored_source_only_changes_hand_labels(self):
        frame = (np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 1000, np.float32),
                 Calibration(500, 500, 320, 240))
        tracker = SimpleNamespace(process=lambda *a: [], close=lambda: None)
        for mirrored in (True, False):
            provider = SimpleNamespace(read=lambda: frame, release=lambda: None, mirrored=mirrored)
            with patch.object(app_module, 'HandTracker', return_value=tracker) as make:
                app_module.main_loop(AlignedRgbdSource(provider), '3D', frame_limit=1, display=False)
            self.assertEqual(make.call_args.kwargs['mirrored_input'], mirrored)

    def test_missing_sdk_and_webcam_does_not_load_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'library missing'):
                load_sdk(tmp)
            args = parse_options(['--camera', 'webcam', '--config', str(Path(tmp)/'absent')])
            with patch('gesture_drawing.integration.astra_openni.load_sdk', side_effect=AssertionError):
                self.assertEqual(open_source(args), (None, '2D'))
            args.mode = '3D'
            with self.assertRaisesRegex(RuntimeError, '3D requires'):
                open_source(args)

    def test_explicit_astra_error_and_auto_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_options(['--camera', 'astra', '--config', str(Path(tmp)/'absent')])
            with patch('gesture_drawing.integration.astra_openni.AstraOpenNIProvider', side_effect=RuntimeError('offline')):
                with self.assertRaisesRegex(RuntimeError, 'offline'):
                    open_source(args)
                args.camera = 'auto'
                self.assertEqual(open_source(args), (None, '2D'))

    def test_keyboard_mode_request_reports_missing_depth(self):
        app = Coordinator()
        panel = Controls(app.submit)
        panel.key(ord('x'), app.get_ui_state())
        self.assertEqual(len(app.queue), 0)
        panel.key(ord('2'), app.get_ui_state())
        app.commands()
        self.assertEqual(app.get_ui_state().mode, '2D')
        self.assertIn('3D requires', app.get_ui_state().diagnostic)

    def test_3d_eraser_selects_visible_only_and_undo_groups(self):
        app = Coordinator(True)
        app.submit(AppCommand(CommandKind.SET_MODE, '3D'))
        app.commands()
        for p in [[0, 0, 1000], [0, 0, 500], [1000, 0, 500]]:
            app.store.add(p, (255, 0, 0))
        app.store.finish()
        ids, points, _ = app.arrays()
        k = Calibration(100, 100, 20, 20)
        depth = np.full((41, 41), 2000, np.float32)
        self.assertEqual(visible_ids(ids, points, k, depth, (20, 20)), (1,))
        depth[:] = 100
        self.assertEqual(visible_ids(ids, points, k, depth, (20, 20)), ())
        depth[:] = np.nan
        self.assertEqual(visible_ids(ids, points, k, depth, (20, 20)), (1,))
        app.erase_visible((1,))
        app.erase_visible((0,))
        app.finish()
        self.assertEqual(len(app.store.history), 2)
        app.store.undo()
        self.assertEqual(app.store.arrays()[0], ids)
        np.testing.assert_array_equal(app.store.arrays()[1], points)

    def test_wheel_roll_and_translation_do_not_scale_or_drift(self):
        # Opposite anatomical MCP ordering gives matching dorsal normals.
        left = np.tile([-100., 0, 1000], (21, 1))
        right = left+[200, 0, 0]
        left[5] += [-10, -40, 0]
        left[17] += [10, -40, 0]
        right[5] += [10, -40, 0]
        right[17] += [-10, -40, 0]
        center, basis = wheel_pose(left, right)
        app = Coordinator(True)
        store = app.stores['3D']
        original = np.array([[50., 20, 900], [-50, 20, 1100]])
        for p in original:
            store.add(p, (1, 2, 3))
        store.finish()
        for axis in np.eye(3):
            rotation = Rotation.from_rotvec(axis*.5).as_matrix()
            offset = np.array([15, 25, 35])
            new_left = (left-center)@rotation.T+center+offset
            new_right = (right-center)@rotation.T+center+offset
            pose = wheel_pose(new_left, new_right)
            np.testing.assert_allclose(pose[1]@basis.T, rotation, atol=1e-12)
            session = TransformSession(store, (center, basis), 0, 'EMA')
            session.update(pose, 10)
            np.testing.assert_allclose(session.preview, (original-center)@rotation.T+center+offset, atol=1e-8)
            session.commit(store)
            store.undo()
            np.testing.assert_allclose(store.arrays()[1], original, atol=1e-8)
