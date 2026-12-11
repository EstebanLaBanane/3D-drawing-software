"""Camera entry point using robust tracking and the shared drawing coordinator."""
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np

from Hand import Finger
from Interactible import Interactible, Menu
from hand_robustness.tracker import HandTracker
from hand_robustness.gestures import Gesture
from extensions.application.coordinator import Coordinator
from extensions.integration.rgbd_adapter import reconstruct
from extensions.presentation.spatial_renderer import drawing_layer, composite, depth_gauge
from extensions.contracts import AppCommand, CommandKind


def print_name(name: str):
    print(f"My name is {name} !")


def tracked_observations(hands, mode, depth=None, calibration=None):
    """Use measured tracks for edits; retained tracks are display-only.

    PEACE retains the existing two-finger eraser convention. PINCH and UNKNOWN
    lift the pen. Relative landmark Z is used only for gesture shape, never mm.
    """
    labels = {Gesture.POINT: 'Pointing', Gesture.PEACE: 'Erase',
              Gesture.OPEN: 'Open Palm', Gesture.FIST: 'Fist'}
    observations = {}
    # Prefer measured tracks and avoid overwriting one hand with a duplicate label.
    for hand in sorted(hands, key=lambda h: (h.held, h.id)):
        if hand.held or hand.label in observations:
            continue
        geometry = (hand.landmarks[:, :2].copy() if mode == '2D' else
                    reconstruct(hand.landmarks[:, :2], depth, calibration))
        observations[hand.label] = (labels.get(hand.gesture, 'Undetermined'),
                                    hand.gesture == Gesture.OPEN, geometry)
    return observations


def main_loop(rgbd_source=None):
    # [3D-EXT: RG-07] Capture and model initialization used to run at import time.
    # Initialize inside the entry point so tests can import adapters without a camera;
    # retain the webcam defaults and release every initialized resource on failure.
    cap = tracker = None
    app = Coordinator(depth_available=rgbd_source is not None)
    try:
        if rgbd_source is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 840)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # [3D-EXT: RG-02, PAL-01] Replace the motion-outlier buffer and ratio classifier
        # with the supplied per-track One Euro, angle/hysteresis and 4-frame debounce.
        # Raw geometry stays unmirrored; handedness is corrected by the tracker.
        tracker = HandTracker(mirrored_input=False, backend='tasks',
                              model_path=str(Path(__file__).with_name('hand_landmarker.task')))
        menu = Menu(interactibles=[
            Interactible(name='Yellow Rectangle', points=np.array([[10,10],[100,10],[100,75],[10,75]]),
                         action=print_name, fill_color=(0,255,255), hover_color=(0,130,130)),
            Interactible(name='Green Rectangle', points=np.array([[10,110],[100,110],[100,185],[10,185]]),
                         action=print_name, fill_color=(0,255,0), hover_color=(0,130,0))])
        last_shape = None
        while True:
            depth = calibration = None
            if rgbd_source is None:
                ret, frame = cap.read()
            else:
                data = rgbd_source.read()
                ret = data is not None
                if ret:
                    frame, depth, calibration = data
            if not ret:
                app.camera_available = False
                print('Camera frame unavailable')
                break
            timestamp = time.monotonic()
            skip_edits = app.commands()
            if app.quit:
                break
            h, w = frame.shape[:2]
            # A change in acquisition geometry invalidates pixel filter state.
            if last_shape is not None and last_shape != (h,w):
                app.finish()
                tracker.reset_tracking()
                skip_edits = True
            last_shape = (h,w)
            hands = tracker.process(frame, timestamp)
            observations = tracked_observations(hands, app.mode, depth, calibration)
            right = next((hand for hand in hands if hand.label == 'Right' and not hand.held), None)
            held_right = right is None and any(hand.label == 'Right' and hand.held for hand in hands)
            finger = None
            if right is not None and right.gesture == Gesture.POINT:
                x,y = right.index_tip
                finger = Finger('index', [], SimpleNamespace(x=x/w,y=y/h))

            # [3D-EXT: UI-01] Preserve the teammates' original menu and hover semantics.
            # No new controls are rendered or activated; only current samples hit-test.
            frame = menu.draw_interactibles(frame)
            menu.check_interactions(finger=finger, frame=frame)
            pointer = None if finger is None else finger.get_tip_pos(h,w)
            captured = pointer is not None and any(
                item.min_x <= pointer[0] <= item.max_x and item.min_y <= pointer[1] <= item.max_y
                for item in menu.interactibles)
            app.step(observations, timestamp, captured, skip=skip_edits,
                     preconfirmed=True, held_right=held_right)
            if app.quit:
                break
            ids, positions, colors = app.arrays()
            paths = app.store.stroke_paths(ids) if app.mode == '2D' else None
            frame = composite(frame,drawing_layer(frame.shape,positions,colors,calibration,depth,paths))
            # Retained tracks avoid skeleton flicker, but never feed edits/transforms.
            for hand in hands:
                color = (0,180,255) if hand.held else ((0,0,255) if hand.label == 'Right' else (255,0,0))
                for x,y in hand.landmarks[:,:2]:
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(frame,(int(x),int(y)),5,color,-1)
            frame = cv2.flip(frame,1)
            if app.session is not None:
                cv2.rectangle(frame,(1,1),(w-2,h-2),(0,255,0),3)
            if app.mode == '3D':
                hand = observations.get('Right')
                depth_gauge(frame,positions,depth,None if hand is None else hand[2][8])
            cv2.imshow('Camera Feed',frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key in (ord('z'),26):
                app.submit(AppCommand(CommandKind.UNDO))
    finally:
        app.finish()
        if cap is not None:
            cap.release()
        if rgbd_source is not None:
            rgbd_source.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main_loop()
