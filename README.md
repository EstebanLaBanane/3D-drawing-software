# Gesture-controlled drawing

Run `python detector.py` after `python -m pip install -r requirements.txt`.
The model is loaded from `hand_landmarker.task` beside the entry point.

The main application uses `hand_robustness`: One Euro landmark smoothing,
angle-based gestures with hysteresis and four-frame confirmation, wrist-based
identity matching and handedness voting. Only fresh measurements edit geometry.
Brief dropouts retain the skeleton and unfinished stroke; loss ends transforms.

Use the right index finger alone to draw; index and middle fingers erase in 2D.
Two open palms rotate and translate. Pinch or fist lifts the pen.
2D strokes use a 3 px minimum step and display-only Chaikin smoothing.
`z` undoes a whole action, `q` exits. UI controls are reserved for teammates.

Tests:

    python -m unittest discover -s tests -v
    python hand_robustness/test_synthetic.py
    python hand_robustness/test_tracking.py

See [implementation notes](IMPLEMENTATION_NOTES.md) for RGB-D integration and limits.


## Contributions

- **Marvin (@marvintzr)**: hand tracking robustness (`hand_robustness/`)
  - Smooths the hand landmarks to reduce shaking
  - Makes gesture detection more stable, so it flickers less between gestures
  - Keeps tracking through brief dropouts and stops left/right hands swapping
  - Smooths the drawn strokes
