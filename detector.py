import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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

def main_loop():

    yellow_color_rectangle = Interactible(name="Yellow Rectangle", points=np.array([[10, 10], [100, 10], [100, 75], [10, 75]]), action=print_name, fill_color=(0, 255, 255), hover_color=(0, 130, 130))
    green_color_rectangle = Interactible(name="Green Rectangle", points=np.array([[10, 110], [100, 110], [100, 185], [10, 185]]), action=print_name, fill_color=(0, 255, 0), hover_color=(0, 130, 0))

    menu = Menu(interactibles=[yellow_color_rectangle,green_color_rectangle])
    position_memory_size = 20
    last_left_positions = deque(maxlen=position_memory_size)
    last_right_positions = deque(maxlen=position_memory_size)
    gesture_counter = ["Undetermined",1]
    gesture_safety_buffer = 10 # Amount of frames in a row a gesture has to be detected to change
    drawn_points = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=RGB_frame)
        result = detector.detect(image)

        frame = menu.draw_interactibles(frame=frame)
        for pixel_x, pixel_y in drawn_points:
            cv2.circle(frame, (pixel_x, pixel_y), 3, (255,255,255),thickness=3)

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

                
                gesture = hand.get_hand_gesture(h, w)
                if gesture == gesture_counter[0]:
                    gesture_counter[1]+=1
                else:
                    gesture_counter[0],gesture_counter[1] = gesture, 1
                
                if gesture_counter[1] >= gesture_safety_buffer:
                    hand.current_gesture = gesture_counter[0]

                finger = None
                # print(hand.current_gesture)
                #Decide action hand
                if hand_name == hand_right.side:
                    if hand.current_gesture == "Pointing":
                        finger = hand.fingers["index"]
                        drawn_points.add(finger.get_tip_pos(frame_height=h,frame_width=w))
                    elif hand.current_gesture == "Erase":
                        pass

                if hand_name == hand_right.side and hand.current_gesture == "Fist":
                    pass
                
                menu.check_interactions(finger=finger, frame=frame)
                

        frame = cv2.flip(frame, 1)  # Flip the frame horizontally for a mirror effect
        cv2.imshow('Camera Feed', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_loop()