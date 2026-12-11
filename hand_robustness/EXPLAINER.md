# Hand tracking robustness: standalone module (proposal)

Written to sit NEXT TO the existing project, not inside it. Nothing from the team repo was
edited or even cloned. This is a proposal for the team to review before anything is merged.

## The 4 problems and the fix for each

| Symptom in the current app | Cause | Fix (file) |
|---|---|---|
| Skeleton shakes even when the hand is still | MediaPipe landmarks have a few px of noise every frame | **One Euro filter** on all 21 landmarks (`filters.py`) |
| Gesture flickers POINT/UNKNOWN/POINT, pen lifts mid-stroke | Hard "finger up" tests sit right on a threshold; any noise flips them | **Angle features + hysteresis + debounce** (`gestures.py`) |
| Hand vanishes for 1-2 frames, stroke breaks | MediaPipe loses tracking briefly | **Dropout hold** (`tracker.py`, `hold_frames`) |
| Left/Right swaps randomly, right-hand-only logic breaks | Raw handedness is a per-frame guess | **Track identity by wrist position + majority vote** (`tracker.py`) |
| Dotted / jagged drawing | Raw points, one per frame | **Strokes as polylines**, min step, Chaikin smoothing (`strokes.py`) |

## Why One Euro instead of "a buffer" (moving average)?
A buffer of N frames averages N points. Big N = steady but laggy; small N = responsive but shaky,
and you pay the lag even while moving fast. The One Euro filter adapts: **still hand -> heavy
smoothing, fast hand -> almost none.** Two knobs, tuned in pixels:
- `min_cutoff` (default 0.7): lower = steadier when still, more lag at slow speeds
- `beta` (default 0.02): higher = less lag when moving fast, a bit more jitter
Each landmark is filtered separately, so a still palm can be rock-solid while a fingertip moves.
On synthetic 2px noise: jitter 2.0px -> 0.7px when still, ~7px mean lag at ~660px/s.
(Real webcam noise differs. Treat these as starting values and tune with the demo.)

## Why the gesture classifier is harder to fool
1. **Angles, not positions.** Finger = extended when the MCP-PIP-tip angle is near 180 deg.
   Rotating the hand or moving it toward the camera doesn't change angles (tested with random 3D rotations).
2. **Hysteresis (Schmitt trigger).** Turn "extended" ON above 160 deg, OFF below 140 deg. A finger
   hovering at 150 deg stays in whatever state it was in instead of toggling every frame.
3. **Debounce.** The published gesture changes only after the new raw gesture is seen 4 frames
   in a row (~0.13 s at 30 fps). UNKNOWN frames never replace the current gesture.
The classifier runs on the *smoothed* landmarks, so filter noise doesn't leak into it.
Trade-off: debounce adds ~4 frames of latency to pen-up/pen-down. Lower `confirm_frames` if it feels sluggish.

## How to use (3 lines)
```python
tracker = HandTracker(mirrored_input=True)     # True if you cv2.flip(frame,1) first
hands = tracker.process(frame)                 # list[HandState]
right = tracker.get(hands, "Right")
if right and right.gesture == Gesture.POINT and not right.held:
    x, y = right.index_tip                     # smoothed fingertip, pixels
```
`python demo.py` runs it on your webcam: [f] toggles smoothing on/off so you can SEE the difference,
[s] overlays the raw skeleton (red) under the smoothed one (green).

## Gemini camera / 3D (future)
`HandState.landmarks` is (21,3) with z scaled like x. For the depth camera, replace column z of
the index tip with the sensor's depth at pixel (x,y); sample a small median window, not one pixel,
since depth maps have holes. The filter works on N x D arrays, so feed it 3D points unchanged.
(Palm rotation for the rotation matrix: build an orthonormal frame from landmarks 0, 5, 17.)

## KNOWN LIMITS / what is NOT verified
- **Not run against a real webcam.** The cloud sandbox has no camera. Tested: filter maths,
  gesture logic (synthetic hands, incl. rotations), identity/label voting/dropout (fake detections).
  NOT tested: the actual MediaPipe calls in `HandTracker._detect`. Run `demo.py` first.
- **MediaPipe version split.** Newer MediaPipe (>= ~0.10.30) removed `mp.solutions`. The tracker
  supports both: legacy `mp.solutions.hands` (auto-used if present) and the newer Tasks API
  (needs `model_path="hand_landmarker.task"`). The legacy branch is the more likely one for the
  team, but I could not execute either branch here.
- Synthetic hands are idealised; real fists/pinches vary. Thresholds live in `GestureClassifier(...)`.
- Handedness assumes the frame is mirrored; set `mirrored_input` to match what the team does.
- Doesn't touch the hover-menu code.

## Files
filters.py, gestures.py, tracker.py, strokes.py: the module. demo.py: webcam demo.
synth.py, test_synthetic.py, test_tracking.py: tests (`python test_synthetic.py`, `python test_tracking.py`).
