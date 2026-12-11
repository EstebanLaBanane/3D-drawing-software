import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# [3D-EXT: ARC-01] Previously only the original classes were used; new modules extend functionality without replacing Hand or MediaPipe.
# External extension modules are added while preserving the original loop and APIs.
import time
from extensions.application.coordinator import Coordinator
from extensions.application.palm_gesture import is_open_palm
from extensions.integration.rgbd_adapter import reconstruct
from extensions.presentation.spatial_renderer import drawing_layer, composite, depth_gauge
from extensions.contracts import AppCommand, CommandKind
from Hand import Hand
from Interactible import Interactible, Menu

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# ========== BASIC_SKELETON ==========
base_detector_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
detector_options = vision.HandLandmarkerOptions(base_options=base_detector_options,
                                       num_hands=2)
detector = vision.HandLandmarker.create_from_options(detector_options)

def print_name(name :str):
    print(f"My name is {name} !")

def euclidian_distance(x1,y1,x2,y2):
    return np.sqrt((x2-x1)**2 + (y2-y1)**2)

def get_avg_landmark_distance(ldmk_1 : list, ldmk_2 : list):
    distance = 0
    for finger1, finger2 in zip(ldmk_1, ldmk_2):
        distance+= euclidian_distance(finger1.x,finger1.x,finger2.x,finger2.x)

    return distance/21

def get_avg_last_landmarks_distance(last_positions : deque):
    distance = 0
    for i in range(0, len(last_positions)-1):
        distance+= get_avg_landmark_distance(last_positions[i], last_positions[i+1])

    return distance/len(last_positions)

# [3D-EXT: OM-03] Previously the entry point supported only a webcam; an RGB-D source supplies metric depth.
# The optional source is passed explicitly; calling without arguments remains supported.
def main_loop(rgbd_source=None):

    yellow_color_rectangle = Interactible(name="Yellow Rectangle", points=np.array([[10, 10], [100, 10], [100, 75], [10, 75]]), action=print_name, fill_color=(0, 255, 255), hover_color=(0, 130, 130))
    green_color_rectangle = Interactible(name="Green Rectangle", points=np.array([[10, 110], [100, 110], [100, 185], [10, 185]]), action=print_name, fill_color=(0, 255, 0), hover_color=(0, 130, 0))

    menu = Menu(interactibles=[yellow_color_rectangle,green_color_rectangle])
    position_memory_size = 20
    last_left_positions = deque(maxlen=position_memory_size)
    last_right_positions = deque(maxlen=position_memory_size)
    # [3D-EXT: RG-02, AH-01] The shared counter mixed hands and the set had no history; the coordinator now owns this state.
    # Confirmation is per hand and stores are independent; the 10-frame threshold is preserved.
    app = Coordinator(depth_available=rgbd_source is not None)

    try:
        while True:
            # [3D-EXT: OM-01, OM-03, RG-07] The original webcam capture remains the default; an external RGB-D source is now supported.
            # The source must supply aligned depth in mm; relative landmark Z is never treated as metric depth.
            depth = calibration = None
            if rgbd_source is None:
                ret, frame = cap.read()
            else:
                data = rgbd_source.read()
                ret = data is not None
                if ret: frame, depth, calibration = data
            if not ret:
                app.camera_available = False
                app.diagnostic = 'Camera frame unavailable'
                print(app.diagnostic)
                break
            timestamp = time.monotonic()
            skip_edits = app.commands()
            observations = {}
            finger = None
            RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=RGB_frame)
            result = detector.detect(image)

            frame = menu.draw_interactibles(frame=frame)
            # [3D-EXT: SV-09] Previously points were rendered before updates, delaying new samples by one frame.
            # The layer is now rendered after actions, including frames without hands; white color and radius are preserved.

            if result.hand_landmarks:
                h, w, _ = frame.shape
                hand_left = Hand(color=(255,0,0),side="Left")
                hand_right = Hand(color=(0,0,255), side="Right")
                for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                    hand_name = handedness[0].category_name
                    if hand_name == hand_left.side:
                        hand = hand_left
                        last_positions = last_left_positions
                    else:
                        hand = hand_right
                        last_positions = last_right_positions

                    # Compare average movement in between last positions to difference from last check
                    if len(last_positions) < position_memory_size:
                        last_positions.append(hand_landmarks)
                    else:
                        avg_distance = get_avg_landmark_distance(hand_landmarks, last_positions[-1])
                        buffer_avg_distances = get_avg_last_landmarks_distance(last_positions)
                        if avg_distance >= buffer_avg_distances*10:
                            print(f"Distance entre deux mesure : {avg_distance:02f}, distance moyenne buffer : {buffer_avg_distances:02f}")
                            hand_landmarks = last_positions[-1]
                        else:
                            last_positions.append(hand_landmarks)

                    hand.update_landmarks(hand_landmarks)

                    for (cx, cy) in hand.get_landmark_positions(h, w):
                        cv2.circle(frame, (cx, cy), 5, hand.color, -1)

                
                    # [3D-EXT: PAL-01, RG-02] Previously actions and menu updates ran separately for each hand, preventing joint gesture handling.
                    # Both hands are now collected first; the original classifier and Finger extraction remain unchanged.
                    gesture = hand.get_hand_gesture(h, w)
                    normalized = np.array([[lm.x,lm.y,lm.z] for lm in hand_landmarks])
                    pixels = normalized[:,:2] * [w,h]
                    geometry = pixels if app.mode == '2D' else reconstruct(pixels,depth,calibration)
                    observations[hand_name] = (gesture,is_open_palm(normalized),geometry)
                    if hand_name == 'Right' and gesture == 'Pointing':
                        finger = hand.fingers['index']

            # [3D-EXT: UI-01, RG-05] Previously the menu updated multiple times or not at all without hands; it now updates once per frame.
            # Timer and selection behavior are preserved; pointer capture prevents drawing under the interface.
            menu.check_interactions(finger=finger, frame=frame)
            pointer = None if finger is None else finger.get_tip_pos(*frame.shape[:2])
            captured = False
            if pointer is not None:
                captured |= any(item.min_x<=pointer[0]<=item.max_x and item.min_y<=pointer[1]<=item.max_y
                                for item in menu.interactibles)
            app.step(observations,timestamp,captured,skip=skip_edits)
            if app.quit: break
            _, positions, colors = app.arrays()
            frame = composite(frame,drawing_layer(frame.shape,positions,colors,calibration,depth))

            frame = cv2.flip(frame, 1)  # Flip the frame horizontally for a mirror effect
            # [3D-EXT: TR-01, UI-01] The extension previously drew buttons and status text here.
            # UI work is reserved for teammates; keep only the core transform indicator.
            # The original menu and single mirror remain unchanged.
            if app.session is not None:
                cv2.rectangle(frame,(1,1),(frame.shape[1]-2,frame.shape[0]-2),(0,255,0),3)
            if app.mode == '3D':
                right = observations.get('Right')
                depth_gauge(frame,positions,depth,None if right is None else right[2][8])
            cv2.imshow('Camera Feed', frame)

            # [3D-EXT: AH-01] Previously only q was handled; Undo is added for history while preserving the quit behavior.
            # Undo via z or the Ctrl+Z key code is queued for the next frame; backend support requires manual verification.
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            if key in (ord('z'),26): app.submit(AppCommand(CommandKind.UNDO))

    finally:
        # [3D-EXT: TR-07, RG-07] Previously only windows were closed; pending history and the capture source must now be finalized.
        # Finalize the action and release the camera even on exceptions; window cleanup is preserved.
        app.finish()
        cap.release()
        if rgbd_source is not None: rgbd_source.release()
        detector.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main_loop()
