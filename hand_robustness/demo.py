"""Webcam demo for the robustness module.  Run:  python demo.py

Keys:  q quit | c clear drawing | f toggle smoothing ON/OFF (compare!)
       s toggle showing the raw (red) skeleton under the smoothed (green) one

Draw: right hand, index finger only (POINT). Any other gesture lifts the pen.
"""
import time
import cv2
import numpy as np
from tracker import HandTracker
from gestures import Gesture
from strokes import StrokeBuilder

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),
               (11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),
               (19,20),(0,17)]


def draw_skeleton(img, lm, color, thick=2):
    p = lm[:, :2].astype(int)
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(p[a]), tuple(p[b]), color, thick)
    for q in p:
        cv2.circle(img, tuple(q), 3, color, -1)


def main():
    cap = cv2.VideoCapture(0)
    tracker = HandTracker(mirrored_input=True)   # we flip below
    strokes = StrokeBuilder(min_step=3.0)
    smoothing, show_raw = True, True
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame, time.monotonic())
        right = tracker.get(hands, "Right")

        for h in hands:
            if show_raw:
                draw_skeleton(frame, h.raw_landmarks, (0, 0, 255), 1)
            draw_skeleton(frame, (h.landmarks if smoothing else h.raw_landmarks),
                          (0, 255, 0) if not h.held else (0, 200, 255))
            x, y = h.landmarks[0, :2].astype(int)
            cv2.putText(frame, f"{h.label} {h.gesture.value} (raw {h.raw_gesture.value})",
                        (x - 40, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if right is not None and right.gesture == Gesture.POINT and not right.held:
            pt = right.index_tip if smoothing else tuple(right.raw_landmarks[8, :2])
            strokes.add(pt)
            cv2.circle(frame, (int(pt[0]), int(pt[1])), 8, (255, 0, 255), 2)
        else:
            strokes.end_stroke()

        for s in strokes.smoothed():
            cv2.polylines(frame, [s.astype(np.int32)], False, (255, 0, 255), 3)

        cv2.putText(frame, f"smoothing: {'ON' if smoothing else 'OFF'}  [f] [s] [c] [q]",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("hand robustness demo", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        elif k == ord("c"): strokes.clear()
        elif k == ord("f"): smoothing = not smoothing
        elif k == ord("s"): show_raw = not show_raw
    tracker.close(); cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
