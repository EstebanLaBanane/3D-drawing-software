"""Camera entry point using robust tracking and the shared drawing coordinator."""
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np

from Hand import Finger
from extensions.presentation.ui.menu import build_menu
from hand_robustness.tracker import HandTracker
from hand_robustness.gestures import Gesture
from extensions.application.coordinator import Coordinator
from extensions.integration.rgbd_adapter import reconstruct
from extensions.presentation.spatial_renderer import drawing_layer, composite, depth_gauge
from extensions.contracts import AppCommand, CommandKind
# [3D-EXT: OM-01, UI-01] A ready RGB-D source could previously only be injected from
# Python, and commands had no controls. Separate CLI/UI adapters are connected here;
# capture, recognition and the single loop stay in this file, and the SDK loads lazily.
from extensions.presentation.ui.controls import Controls
from extensions.integration.launch import parse_options, open_source
# [3D-EXT: AH-04, SV-05] The 3D eraser used to be a stub. A separate selection checks
# visibility; the coordinator is still the only owner of edits.
from extensions.application.visible_selection import visible_ids
# [3D-EXT: OM-03, SV-05] Hand depth used to be one sensor pixel per landmark: it was
# empty below ~46 cm and could return the wall. The new module validates it and
# estimates it at close range; webcam 2D does not use it.
from extensions.application.hand_depth import HandDepth


def print_name(name: str):
    print(f"My name is {name} !")


def tracked_observations(hands, mode, depth=None, calibration=None, geometry=None):
    """Use measured tracks for edits; retained tracks are display-only.

    PEACE retains the existing two-finger eraser convention. PINCH and UNKNOWN
    lift the pen. Relative landmark Z is used only for gesture shape, never mm.
    `geometry` maps track id to mm landmarks from HandDepth; without it, the
    sensor is sampled directly as before.
    """
    labels = {Gesture.POINT: 'Pointing', Gesture.PEACE: 'Erase',
              Gesture.OPEN: 'Open Palm', Gesture.FIST: 'Fist'}
    observations = {}
    # Prefer measured tracks and avoid overwriting one hand with a duplicate label.
    for hand in sorted(hands, key=lambda h: (h.held, h.id)):
        if hand.held or hand.label in observations:
            continue
        if mode == '2D': points = hand.landmarks[:, :2].copy()
        elif geometry is not None and hand.id in geometry: points = geometry[hand.id]
        else: points = reconstruct(hand.landmarks[:, :2], depth, calibration)
        observations[hand.label] = (labels.get(hand.gesture, 'Undetermined'),
                                    hand.gesture == Gesture.OPEN, points)
    return observations


def main_loop(rgbd_source=None, initial_mode='2D', frame_limit=None, display=True):
    # [3D-EXT: RG-07] Capture and model initialization used to run at import time.
    # Initialize inside the entry point so tests can import adapters without a camera;
    # retain the webcam defaults and release every initialized resource on failure.
    cap = tracker = None
    app = Coordinator(depth_available=rgbd_source is not None)
    # [3D-EXT: OM-03, OM-05] The app always started in 2D. The initial mode now goes through
    # the normal command contract; calling main_loop() still starts in 2D.
    app.submit(AppCommand(CommandKind.SET_MODE, initial_mode))
    controls = Controls(app.submit)
    processed = 0; started = time.monotonic()
    try:
        if rgbd_source is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 840)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # [3D-EXT: RG-02, PAL-01] Replace the motion-outlier buffer and ratio classifier
        # with the supplied per-track One Euro, angle/hysteresis and 4-frame debounce.
        # Raw geometry stays unmirrored; handedness is corrected by the tracker.
        # A source that is already mirrored (Astra) must not have its labels swapped,
        # or the left hand draws. The displayed image itself is not affected.
        tracker = HandTracker(mirrored_input=getattr(rgbd_source, 'mirrored', False), backend='tasks',
                              model_path=str(Path(__file__).with_name('hand_landmarker.task')))
        # [UI] Menu with color/undo/clear buttons. Old: two test rectangles that only printed a name.
        # Now: buttons send commands to the Coordinator; draw/check calls below are unchanged.
        menu = build_menu(app)
        last_shape = None
        hand_depth = HandDepth()
        # [3D-EXT: UI-01, FIL-01] The controls only send commands and never modify the store.
        # Headless mode checks the real camera without a second loop and without opening
        # windows on the desktop.
        if display:
            cv2.namedWindow('Camera Feed')
            cv2.setMouseCallback('Camera Feed', controls.mouse)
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
                hand_depth.reset()
                skip_edits = True
            last_shape = (h,w)
            hands = tracker.process(frame, timestamp)
            # One geometry per frame for drawing, transforms, eraser and gauge. `scene`
            # also contains the hands the sensor is too close to see, so they hide
            # points behind them; `depth` stays the raw sensor frame.
            geometry = hand_depth.update(hands, depth, calibration, timestamp)
            scene = None if depth is None else hand_depth.fill(hands, depth)
            observations = tracked_observations(hands, app.mode, depth, calibration, geometry)
            right = next((hand for hand in hands if hand.label == 'Right' and not hand.held), None)
            held_right = right is None and any(hand.label == 'Right' and hand.held for hand in hands)
            # Buttons and eraser belong to the left hand; the right hand only draws.
            left = next((hand for hand in hands if hand.label == 'Left' and not hand.held), None)
            held_left = left is None and any(hand.label == 'Left' and hand.held for hand in hands)
            finger = None
            if left is not None and left.gesture == Gesture.POINT:
                x,y = left.index_tip
                finger = Finger('index', [], SimpleNamespace(x=x/w,y=y/h))

            # [3D-EXT: UI-01] Preserve the teammates' original menu and hover semantics.
            # No new controls are rendered or activated; only current samples hit-test.
            frame = menu.draw_interactibles(frame)
            menu.check_interactions(finger=finger, frame=frame)
            pointer = None if finger is None else finger.get_tip_pos(h,w)
            # The right hand cannot press buttons, but it must not draw over them either.
            pen = right.index_tip if right is not None and right.gesture == Gesture.POINT else None
            captured = pen is not None and any(
                item.min_x <= pen[0] <= item.max_x and item.min_y <= pen[1] <= item.max_y
                for item in menu.interactibles)
            # [3D-EXT: UI-01, RG-05] The controls use mirrored screen coordinates: only the pointer
            # is converted, physical XYZ is never mirrored. The coordinator consumes a mode
            # command and skips editing for that frame.
            controls.layout(w, h)
            controls.pointer(None if pointer is None else (w-1-pointer[0], pointer[1]), timestamp)
            # [3D-EXT: RG-06] UI commands used to be consumed inside step, so the external eraser
            # did not see that edits were blocked. Apply them before the step and pass the shared
            # skip flag to both paths, keeping the priority of Undo and mode changes.
            skip_edits = app.commands() or skip_edits
            was_transforming = app.session is not None
            app.step(observations, timestamp, captured, skip=skip_edits,
                     preconfirmed=True, held_right=held_right, held_left=held_left)
            # [3D-EXT: AH-04, RG-06] In 2D the eraser works inside step. In 3D, select only the
            # currently visible pixels under the two fingers; there are no edits after a mode or
            # Undo command, nor on the frame that ends a transformation.
            if (app.mode == '3D' and not skip_edits and not was_transforming and
                    not app.queue and left is not None and left.gesture == Gesture.PEACE and
                    app.session is None and not app.suppressed and
                    left.id in geometry and np.isfinite(geometry[left.id][8]).all()):
                erase_ids, erase_positions, _ = app.arrays()
                app.erase_visible(visible_ids(erase_ids, erase_positions, calibration, scene, left.index_tip,
                                              sizes=app.sizes(erase_ids),
                                              strokes=app.store.stroke_paths(erase_ids)))
            if app.quit:
                break
            ids, positions, colors = app.arrays()
            sizes = app.sizes(ids)
            paths = app.store.stroke_paths(ids)
            frame = composite(frame,drawing_layer(frame.shape,positions,colors,calibration,scene,paths,sizes))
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
                # [3D-EXT: OM-05] The UI may have changed mode during this frame: refresh only the
                # gauge data, so that pixel XY is not mistaken for XYZ.
                observations = tracked_observations(hands, app.mode, depth, calibration, geometry)
                hand = observations.get('Right')
                depth_gauge(frame,positions,depth,None if hand is None else hand[2][8])
            # [3D-EXT: FIL-01, UI-01, RG-07] Only q/z existed before. Added a visible status line
            # for mode, filter and diagnostics, plus mouse/hover and keyboard controls.
            # The final mirror is still applied only once; text is drawn after it.
            controls.draw(frame, app.get_ui_state())
            processed += 1
            if display:
                cv2.imshow('Camera Feed',frame)
                controls.key(cv2.waitKey(1) & 0xFF, app.get_ui_state())
                if cv2.getWindowProperty('Camera Feed', cv2.WND_PROP_VISIBLE) < 1: break
            if frame_limit is not None and processed >= frame_limit: break
    finally:
        app.finish()
        if cap is not None:
            cap.release()
        if rgbd_source is not None:
            rgbd_source.release()
        if tracker is not None:
            tracker.close()
        # [3D-EXT: RG-07] A normal run closes its windows as before; a headless check does not
        # need a working graphical environment.
        if display: cv2.destroyAllWindows()
    return {'frames': processed, 'elapsed_s': time.monotonic()-started, 'mode': app.mode}


if __name__ == '__main__':
    # [3D-EXT: OM-01, OM-03, RG-07] Startup used to always open webcam 0. The CLI creates the
    # Astra adapter and selects 3D; auto falls back to the webcam when the SDK is missing,
    # while an explicit Astra request reports the error instead of silently using 2D.
    options = parse_options()
    try:
        source, mode = open_source(options)
        print(main_loop(source, mode, options.frames, not options.headless))
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(f'Camera/application error: {error}')
