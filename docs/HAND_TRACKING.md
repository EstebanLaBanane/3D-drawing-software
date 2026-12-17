# Hand tracking

Code: `gesture_drawing/application/tracking/`. It was first written as the standalone
`hand_robustness/` proposal and is now part of the application.

## The problems and the fix for each

| Symptom | Cause | Fix (file) |
|---|---|---|
| Skeleton shakes even when the hand is still | MediaPipe landmarks have a few px of noise every frame | **One Euro filter** on all 21 landmarks (`one_euro.py`) |
| Gesture flickers POINT/UNKNOWN/POINT, pen lifts mid-stroke | Hard "finger up" tests sit right on a threshold; any noise flips them | **Angle features + hysteresis + debounce** (`gestures.py`) |
| Hand vanishes for 1-2 frames, stroke breaks | MediaPipe loses tracking briefly | **Dropout hold** (`tracker.py`, `hold_frames`) |
| Left/Right swaps randomly, hand roles break | Raw handedness is a per-frame guess | **Track identity by wrist position + majority vote** (`tracker.py`) |
| Wrong or missing 3D depth close to the camera | The Astra measures nothing below ~46 cm | **Depth from apparent hand size** (`hand_depth.py`) |
| Dotted / jagged drawing | Raw points, one per frame | Display-only smoothing: Chaikin in 2D, Catmull-Rom splines in 3D (`presentation/stroke_geometry.py`) |

## Why One Euro instead of a moving average?
A buffer of N frames averages N points. Big N = steady but laggy; small N = responsive but shaky,
and you pay the lag even while moving fast. The One Euro filter adapts: **still hand -> heavy
smoothing, fast hand -> almost none.** Two knobs, tuned in pixels:
- `min_cutoff` (default 0.7): lower = steadier when still, more lag at slow speeds
- `beta` (default 0.02): higher = less lag when moving fast, a bit more jitter

Each landmark is filtered separately, so a still palm can be rock-solid while a fingertip moves.
On synthetic 2px noise: jitter 2.0px -> 0.7px when still, ~7px mean lag at ~660px/s.

## Why the gesture classifier is harder to fool
1. **Angles, not positions.** A finger is extended when the MCP-PIP-tip angle is near 180 deg.
   Rotating the hand or moving it toward the camera doesn't change angles (tested with random 3D rotations).
2. **Hysteresis (Schmitt trigger).** "Extended" turns ON above 160 deg and OFF below 140 deg. A finger
   hovering at 150 deg keeps its state instead of toggling every frame.
3. **Debounce.** The published gesture changes only after the new raw gesture is seen 4 frames
   in a row (~0.13 s at 30 fps). UNKNOWN frames never replace the current gesture.

The classifier runs on the *smoothed* landmarks, so filter noise doesn't leak into it.
Trade-off: debounce adds ~4 frames of latency to pen-up/pen-down (`confirm_frames`).

## Depth close to the camera
`hand_depth.py` combines, per hand, the sensor depth (read on a small window and kept only
where it fits the hand shape) with an estimate z = f x real size / size in pixels. The real
size comes from MediaPipe's world landmarks, calibrated per hand from good sensor readings.
This is why each hand must be held still at 50-80 cm for about a second at every 3D launch.
`HandDepth.fill()` also paints the hands into missing depth pixels so they hide the points behind them.
MediaPipe's relative image Z is never used as a distance.

## Usage
```python
from gesture_drawing.application.tracking.gestures import Gesture
from gesture_drawing.application.tracking.tracker import HandTracker

tracker = HandTracker(mirrored_input=True)     # True if the image is mirrored
hands = tracker.process(frame)                 # list[HandState]
right = tracker.get(hands, "Right")
if right and right.gesture == Gesture.POINT and not right.held:
    x, y = right.index_tip                     # smoothed fingertip, pixels
```
`python tools/hand_tracking_demo.py` runs it on a webcam: [f] toggles smoothing so you can see
the difference, [s] overlays the raw skeleton (red) under the smoothed one (green), [c] clears, [q] quits.

## Known limits
- Tests (`tests/test_hand_tracking.py`, `tests/test_robust_integration.py`) use synthetic hands
  (`tests/synthetic_hands.py`) and fake detections; the MediaPipe call itself needs a camera.
- MediaPipe >= ~0.10.30 removed `mp.solutions`. The tracker uses the legacy API when present,
  otherwise the Tasks API with `models/hand_landmarker.task` (downloaded if missing).
- Synthetic hands are idealised; real fists and pinches vary. Thresholds live in `GestureClassifier(...)`.
- Handedness depends on `mirrored_input`, which must match the camera (the Astra UVC image is mirrored).
