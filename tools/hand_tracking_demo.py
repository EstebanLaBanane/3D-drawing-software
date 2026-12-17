"""Webcam demo of the hand tracker alone.  Run from the project root:

    python tools/hand_tracking_demo.py

Keys: q quit | c clear drawing | f toggle smoothing (compare!) |
      s toggle the raw (red) skeleton under the smoothed (green) one.
Draw with the right index finger only (POINT); any other gesture lifts the pen.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_drawing.application.tracking.gestures import Gesture  # noqa: E402
from gesture_drawing.application.tracking.tracker import MODEL_PATH, HandTracker  # noqa: E402
from gesture_drawing.presentation.stroke_geometry import chaikin  # noqa: E402

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
               (18, 19), (19, 20), (0, 17)]
MIN_STEP = 3.0  # px between stored stroke points


def draw_skeleton(image, landmarks, color, thickness=2):
    points = landmarks[:, :2].astype(int)
    for a, b in CONNECTIONS:
        cv2.line(image, tuple(points[a]), tuple(points[b]), color, thickness)
    for point in points:
        cv2.circle(image, tuple(point), 3, color, -1)


def main():
    capture = cv2.VideoCapture(0)
    tracker = HandTracker(mirrored_input=True, backend="tasks", model_path=str(MODEL_PATH))  # Flipped below
    strokes, pen_down = [], False
    smoothing, show_raw = True, True
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame, time.monotonic())
        right = tracker.get(hands, "Right")

        for hand in hands:
            if show_raw:
                draw_skeleton(frame, hand.raw_landmarks, (0, 0, 255), 1)
            shown = hand.landmarks if smoothing else hand.raw_landmarks
            draw_skeleton(frame, shown, (0, 200, 255) if hand.held else (0, 255, 0))
            x, y = hand.landmarks[0, :2].astype(int)
            text = f"{hand.label} {hand.gesture.value} (raw {hand.raw_gesture.value})"
            cv2.putText(frame, text, (x - 40, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if right is not None and right.gesture == Gesture.POINT and not right.held:
            tip = right.index_tip if smoothing else tuple(right.raw_landmarks[8, :2])
            if not pen_down:
                strokes.append([])
                pen_down = True
            if not strokes[-1] or np.hypot(*np.subtract(tip, strokes[-1][-1])) >= MIN_STEP:
                strokes[-1].append(tip)
            cv2.circle(frame, (int(tip[0]), int(tip[1])), 8, (255, 0, 255), 2)
        else:
            pen_down = False

        for stroke in strokes:
            if len(stroke) >= 2:
                cv2.polylines(frame, [chaikin(stroke).astype(np.int32)], False, (255, 0, 255), 3)

        status = f"smoothing: {'ON' if smoothing else 'OFF'}  [f] [s] [c] [q]"
        cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("hand tracking demo", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            strokes, pen_down = [], False
        elif key == ord("f"):
            smoothing = not smoothing
        elif key == ord("s"):
            show_raw = not show_raw
    tracker.close()
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
