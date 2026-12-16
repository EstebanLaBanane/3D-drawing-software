# Gesture-controlled drawing

Run `python detector.py` after `python -m pip install -r requirements.txt`.
The model is loaded from `hand_landmarker.task` beside the entry point.

## Orbbec Astra (Windows, OpenNI2)

On this PC `camera.local.json` points to the installed OpenNI2 x64 runtime.
Start **`start_3d.cmd`**, or run:

```powershell
python detector.py --camera astra
```

Astra starts in **3D**. The default `python detector.py` tries configured Astra,
then reports the reason and falls back to a webcam in 2D if unavailable.
Force the original webcam path with `python detector.py --camera webcam`.

On another PC copy `camera.example.json` to `camera.local.json`, set `openni`
to the folder containing `OpenNI2.dll` and `OpenNI2/Drivers`, and install the
Orbbec Astra device driver. The runtime architecture must match Python.
Alternatively pass `--openni "C:/path/to/sdk/libs"`. SDK loading is optional;
there are no new Python dependencies. For separate UVC RGB use `--color-index N`
to select **Astra's** color device, never an unrelated webcam.

The bottom panel supports mouse clicks or pointing dwell (2 seconds, leave to
re-arm). Controls: **1** = 2D, **2** = 3D, **M** = toggle mode, **F** = toggle
EMA / One Euro, **Z** or Ctrl+Z = Undo, **Q** or Escape = quit. Click the window
before using keys (English keyboard layout). Filter changes during rotation
appear as pending and apply when the gesture ends. Both modes retain independent
drawings and histories. The original colored rectangles retain their callbacks.

Draw with the right index finger; two extended fingers erase visible points
within a 20 px brush. Two open palms rotate and translate; closing or losing one
hand commits. In 3D invalid fingertip depth skips drawing/erasing. Only visible
3D point footprints are erased; Undo restores the entire erase action.

For a camera/pipeline check without a window:

```powershell
python detector.py --camera astra --headless --frames 30
```

Capture uses 640×480 at 30 Hz, factory RGB intrinsics, hardware depth-to-color
registration and common rectification. Native OpenNI RGB-D uses device timestamps.
On Astra with separate UVC RGB, pairing is bounded to 50 ms by host receipt time;
this does **not** establish exposure synchronization or motion alignment accuracy.
The 60 FPS target is not achievable from the selected 30 Hz capture mode.

The main application uses `hand_robustness`: One Euro landmark smoothing,
angle-based gestures with hysteresis and four-frame confirmation, wrist-based
identity matching and handedness voting. Only fresh measurements edit geometry.
Brief dropouts retain the skeleton and unfinished stroke; loss ends transforms.

Use the right index finger alone to draw; index and middle fingers erase in 2D.
Two open palms rotate and translate. Pinch or fist lifts the pen.
2D strokes use a 3 px minimum step and display-only Chaikin smoothing.
`z` undoes a whole action, `q` exits. Extension UI uses the shared command contract.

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
