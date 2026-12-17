# Gesture-controlled drawing

Run `python detector.py` after `python -m pip install -r requirements.txt`.
The MediaPipe model is loaded from `models/hand_landmarker.task` (downloaded there if missing).

## Orbbec Astra (Windows, OpenNI2)

On this PC `camera.local.json` points to the installed OpenNI2 x64 runtime.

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

### Before you start in 3D: hold your hands still for 1 second

Each time you launch the app in 3D, show **both hands**, fingers visible, at **50-80 cm**
from the camera and **hold them still for about 1 second**, together or one after the
other. The app measures the real size of each hand. It needs this to estimate distance
when a hand is closer than about 46 cm, where the Astra measures nothing. If you skip
this step, close-range depth is less accurate. The 2D mode does not need it.

### Controls

| Hand | Gesture | Action |
| --- | --- | --- |
| **Right** | Index finger alone | Draw |
| **Left** | Index finger held on a button for 1 second | Press the button |
| **Left** | Index and middle fingers | Erase |
| **Both** | Open palms | Move and rotate the drawing |

**The left hand controls all interactions** (color, Size -/+, Undo, Clear and the eraser);
the right hand only draws and cannot press buttons. Leave a button before pressing it again.

Keys: **1** = 2D, **2** = 3D, **M** = toggle mode, **F** = toggle EMA / One Euro, **Z** or Ctrl+Z = Undo, **Q** or Escape = quit. Click the window
before using keys (English keyboard layout). Filter changes during rotation
appear as pending and apply when the gesture ends. Both modes retain independent
drawings and histories.

The eraser removes visible points within a 20 px brush, and erasing pauses drawing.
Closing or losing one hand ends a move/rotation and keeps the result. In 3D, drawing and
erasing are skipped when the fingertip depth can be neither measured nor estimated. Only visible
3D point footprints are erased; Undo restores the entire erase action.

**Close range:** the Astra measures nothing below about 46 cm. Closer than that, the
distance of a hand is *estimated* from its apparent size, and a hand still hides the
points behind it. This relies on the 1-second calibration described above. Other objects closer than 46 cm cannot hide points.

For a camera/pipeline check without a window:

```powershell
python detector.py --camera astra --headless --frames 30
```

Capture uses 640×480 at 30 Hz, factory RGB intrinsics, hardware depth-to-color
registration and common rectification. Native OpenNI RGB-D uses device timestamps.
On Astra with separate UVC RGB, pairing is bounded to 50 ms by host receipt time;
this does **not** establish exposure synchronization or motion alignment accuracy.
The 60 FPS target is not achievable from the selected 30 Hz capture mode.

Hand tracking (`gesture_drawing/application/tracking/`): One Euro landmark smoothing,
angle-based gestures with hysteresis and four-frame confirmation, wrist-based
identity matching and handedness voting. Only fresh measurements edit geometry.
Brief dropouts retain the skeleton and unfinished stroke; loss ends transforms.
Details: [docs/HAND_TRACKING.md](docs/HAND_TRACKING.md).

Pinch or fist lifts the pen.
2D strokes use a 3 px minimum step and display-only Chaikin smoothing. 3D strokes are
displayed as Catmull-Rom splines through the stored points, which are not modified.
`z` undoes a whole action, `q` exits. Extension UI uses the shared command contract.

## Windows executable

```powershell
pip install -r requirements-dev.txt
python tools/build_exe.py            # optional: --openni "C:/path/to/OpenNI2/libs"
```

This produces `dist/GestureDrawing/` and `dist/GestureDrawing.zip` (~165 MB). Unzip it
anywhere and start `GestureDrawing.exe`: no Python is needed. The build bundles the model,
the OpenNI2 runtime (from `--openni` or `camera.local.json`) and a `camera.local.json` with
this PC's Astra `color_index`. The **Orbbec Astra USB driver must still be installed** on
the target PC; without it the executable uses the webcam in 2D. Docker is not used: a
container on Windows cannot easily reach USB cameras or open the OpenCV window.

## Project layout

```
detector.py                      entry point (calls gesture_drawing.app.main)
start_3d.cmd                     Windows shortcut: python detector.py --camera astra
gesture_drawing/
  app.py                         per-frame loop: capture, tracking, coordinator, display
  contracts.py                   AppCommand / UiState / Calibration shared by all layers
  paths.py                       file locations, from source and in the executable
  integration/                   cameras: Astra OpenNI2, UVC color, RGB-D adapter, launch options
  application/
    coordinator.py               owns every edit: drawing, erasing, commands, transforms
    tracking/                    MediaPipe tracker, gestures, One Euro filter, hand depth
    transform/                   two-palm pose, rigid transform session, pose filters
  data/drawing_store.py          points, strokes and undo history
  presentation/                  renderer, stroke splines, visible-point selection
    ui/                          on-screen buttons (menu.py) and keyboard (controls.py)
models/hand_landmarker.task      MediaPipe model
tests/                           unittest suite (synthetic hands, no camera needed)
tools/                           webcam tracking demo, render benchmark, executable build
docs/                            implementation notes, hand tracking, design specifications
```

## Tests and tools

```powershell
python -m unittest discover -s tests -v
python tools/hand_tracking_demo.py      # webcam: [f] smoothing on/off, [s] raw skeleton
python tools/benchmark_render.py        # synthetic render timing
```

Code style: 4 spaces, double quotes, 110 columns, English comments. `pyproject.toml`
configures black and ruff (`pip install -r requirements-dev.txt`, then `black .` and `ruff check .`).

See [implementation notes](docs/IMPLEMENTATION_NOTES.md) for RGB-D integration and limits.


## Contributions

- **Marvin (@marvintzr)**: hand tracking robustness (now `gesture_drawing/application/tracking/`)
  - Smooths the hand landmarks to reduce shaking
  - Makes gesture detection more stable, so it flickers less between gestures
  - Keeps tracking through brief dropouts and stops left/right hands swapping
  - Smooths the drawn strokes
