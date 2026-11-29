import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import Optional, List, Tuple


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# ========== GESTURE_RECOGNIZER ==========
base_recognizer_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
Image = mp.Image

# Shared state for latest gesture (simple string)
_latest_gesture: Optional[str] = None

# Latest landmarks (normalized image coords as floats 0..1)
_latest_landmarks_norm: Optional[List[Tuple[float, float]]] = None
# Standard MediaPipe hand connections (pairs of landmark indices)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),        # Thumb
    (0,5),(5,6),(6,7),(7,8),        # Index
    (5,9),(9,10),(10,11),(11,12),   # Middle
    (9,13),(13,14),(14,15),(15,16), # Ring
    (13,17),(17,18),(18,19),(19,20),# Pinky
    (0,17)                          # Palm base connection
]


def print_result(result, output_image, timestamp_ms: int):
    """Callback for live-stream results, because its an asynchronous API we have to use a callback for its reponse. 

    The demo simpily prints the result
    You could also use the landmarks/classification info to drive your logic or draw overlays on the output_image.
    """

    text = None
    if result and result.gestures:
        # The result contains four components
        # Each component is an array
        # where each element contains the detected result of a single detected hand.

        gesture = result.gestures[0][0]
        handedness = result.handedness[0][0].category_name
        text = f"{handedness} hand - {gesture.category_name} - Confidence: ({gesture.score:.2f})"
        print(f'Reconized: {text}')

    # update shared state
    global _latest_gesture, _latest_landmarks_norm
    _latest_gesture = text

    # store normalized image-space landmarks (x, y)
    if result and getattr(result, 'hand_landmarks', None):
        # result.hand_landmarks is a list of lists (hands x landmarks)
        hand0 = result.hand_landmarks[0]
        _latest_landmarks_norm = [(lm.x, lm.y) for lm in hand0]
    else:
        _latest_landmarks_norm = None


recognizer_options = GestureRecognizerOptions(base_options=base_recognizer_options,
    running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=print_result, # Used for when recognize_async is called below asynchronously (results come back via this callback defined above) 
)
recognizer = GestureRecognizer.create_from_options(recognizer_options)






while True:
    ret, frame = cap.read()
    if not ret:
        break
    RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=RGB_frame)
    # Timestamp in milliseconds is required for LIVE_STREAM mode.
    timestamp_ms = int(time.time() * 1000)

    recognizer.recognize_async(image, timestamp_ms)
    

    frame = cv2.flip(frame, 1)  # Flip the frame horizontally for a mirror effect
    detected_gesture = _latest_gesture
    if detected_gesture:
        cv2.putText(frame, detected_gesture, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    if _latest_landmarks_norm:
        h, w = frame.shape[:2]
        # Convert normalized landmarks to pixel coords.
        pts = [(int((1.0 - x) * w), int(y * h)) for (x, y) in _latest_landmarks_norm]
        # draw connections with a dark outline + colored inner line for visibility
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                # outer outline
                cv2.line(frame, pts[a], pts[b], (0, 0, 0), 10, cv2.LINE_AA)
                # inner colored line
                cv2.line(frame, pts[a], pts[b], (0, 255, 0), 6, cv2.LINE_AA)
        # draw keypoints with outline
        for (x_px, y_px) in pts:
            cv2.circle(frame, (x_px, y_px), 10, (0, 0, 0), -1)
            cv2.circle(frame, (x_px, y_px), 6, (0, 0, 255), -1)
    
    cv2.imshow('Camera Feed', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()