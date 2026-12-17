# SPECIFICATION.md — Gesture-controlled 2D/3D drawing

**Status:** revision 2 — updated requirements; implementation not verified. Supersedes the previous specification. The two-open-palms interpretation below is a disclosed design assumption.  
**Purpose:** instructions for a coding agent integrating new features into an existing team project for 3D Vision Intelligence.  
**Language:** Python; English identifiers, English explanatory comments for changes to existing code. Retain existing comments and conventions.  
**Priority:** preserve the existing implementation and behavior; extend it incrementally, not by rewriting it.

> **Update, 2026-12-16 (takes precedence over the text below).** The right hand only draws.
> The left hand controls all interactions: index finger held on a button for 1 second to
> press it, index and middle fingers to erase. Two open palms still move and rotate.
> In 3D, at every launch, each hand must be held still for about 1 second at 50-80 cm to
> calibrate its size; depth closer than about 46 cm is then estimated. Details:
> `IMPLEMENTATION_NOTES.md`.

> **Update, 2026-12-17: file layout.** The code was reorganised into one package,
> `gesture_drawing/` (`integration/`, `application/` with `tracking/` and `transform/`,
> `data/`, `presentation/` with `ui/`). `extensions/` and `hand_robustness/` no longer exist;
> `Hand.py`, `Interactible.py` and `palm_gesture.py` were removed (`recognizer.py` earlier; the button
> widget is now `presentation/ui/menu.py`). Paths below are historical. Mapping:
> `docs/IMPLEMENTATION_NOTES.md`.

## 1. Mandatory agent instructions (highest priority)

- Treat the existing repository as the source of truth for current implementation. Read all existing Python files, dependency/configuration files and entry points before editing. Inspect the working-tree diff if Git is available; preserve teammates' uncommitted changes. Never reset, overwrite or discard them.
- **Do not change the existing programming logic, architecture, public interfaces, naming, gesture classification strategy, camera/display interaction, or UI behavior unnecessarily.** All new functionality MUST live in new files grouped into architectural packages; existing files receive only indispensable integration hooks or narrowly justified architectural fixes. Never replace an existing file wholesale, even with equivalent code. The logical TO-BE architecture below is not permission to reorganize existing files.
- Existing code may be modified only where necessary to integrate an approved feature or fix a demonstrated blocker. Preserve all unrelated behavior. Do not replace MediaPipe, OpenCV, `Hand`, `Finger`, `Menu`, or the existing main loop with a new framework. Do not migrate to another gesture model or change gesture thresholds wholesale.
- Every changed logical block in a pre-existing file MUST have a nearby, detailed English comment explaining (1) what the previous logic did, (2) why it is insufficient for the approved feature, (3) what exactly changed, and (4) which old behavior remains intact. For a removed/replaced block, place the comment at the replacement/integration point; do not retain dead commented-out code. Use a marker such as `# [3D-EXT: TR-07]`. Explain nontrivial new algorithms too. Do not merely write “fixed bug” or narrate syntax.
- Keep changes minimal and reviewable. Do not perform mass formatting, renaming, unrelated cleanup, dependency upgrades, or destructive Git operations. Do not delete the original prototype or model assets. If an incompatible architectural change seems indispensable, document the conflict and obtain approval before undertaking that change; proceed with independent compatible tasks meanwhile.
- Maintain a change log (`IMPLEMENTATION_NOTES.md`) with file/function, previous behavior, change, reason, requirement/test ID, compatibility impact, and verification result for every modification to existing code. Distinguish observed facts from assumptions. Record any new dependency and its reason.
- No fabricated hardware capabilities, tests, benchmark results, or SDK calls. If the Gemini camera is unavailable, implement and test the camera-independent pipeline with synthetic RGB-D frames; label hardware tests NOT RUN. Never treat MediaPipe relative landmark Z as metric depth.

Example required comment at an integration point (illustrative, not a patch):

```python
# [3D-EXT: TR-01, TR-06]
# The action used to be decided while processing each hand separately.
# A two-hand gesture needs the results of both hands from the same frame,
# otherwise the rotation cannot start and end correctly.
# The existing gesture recognition is kept; only a call to the transform
# module was added, after the data of both hands has been collected.
```

### 1.1 Change boundary and collaboration

- Default to an additive patch. Do not copy existing implementations into replacement files or bypass them with a competing main loop. Preserve legacy recognition rules, thresholds, return labels, model assets and APIs. An open-palm detector is an additive extension, not a new general classifier. Metric depth reconstruction is a new module, not a rewrite of `Hand.py`.
- Existing-file changes are permitted only when a specific requirement cannot be satisfied by an external adapter alone. Examples: a localized import/call, gathering both hands before dispatch, routing a new palm label, or connecting XYZ extraction. Record why a new file alone cannot solve the issue. No unrelated bug fixes, style changes or reformatting.
- Read `TEAM_INTEGRATION_SPEC.md` before changing UI or integration code. UI agents must use the shared command/read-only state contract. Core implementation owns stores, pose/filter state, history, depth and rendering math. Coordinate contract changes with both owners before editing. A proposed folder structure is not permission to move legacy files.

## 2. Goal, scope and black-box view

User draws with the right index finger in front of a camera. The drawing persists as a point cloud. Two open palms activate a virtual wheel: moving the wheel center translates the drawing; rotating the wheel rotates the drawing about its initial center. Ending the open-palm gesture or losing one hand commits the last valid transformation. Interpretation of the new drag requirement: replace the old two-fist activation with two open palms for the combined translation/rotation session. No separate single-palm drag is introduced; if separate rotation and translation gestures are desired, obtain clarification before changing this contract. Fist remains a legacy classifier label but no longer activates the new transform. The output is a live mirrored camera view with drawing, hand/UI overlays and, in 3D, a depth indicator. No scaling, shearing, or deformation.

| Inputs | Outputs |
|---|---|
| Camera color frames; aligned depth and calibration in RGB-D mode | Composited live frame |
| Hand landmarks and gestures | Persistent drawing, temporary transformed drawing |
| Existing UI interactions, Ctrl+Z, quit, mode/filter selection | Updated application state, visible UI feedback |

Two modes: `2D` (ordinary webcam, pixel coordinates, one rotational + two translational DOF) and `3D` (Gemini RGB-D, metric camera-space coordinates in mm, three rotational + three translational DOF). Each has independent drawings and action histories; switching does not convert pixels into mm or destroy drawings. No cloud services, training of ML models, or new GUI framework required.

## 3. AS-IS: inspected source baseline

The four Python source files were inspected during preparation of this specification. This is a static review, not evidence that the program runs. Verify against the actual repository revision before implementing.

| File | Existing behavior and integration constraints |
|---|---|
| `detector.py` | Main entry point `main_loop()`. OpenCV camera 0, requested 840×480. MediaPipe HandLandmarker with `num_hands=2`. Per-hand landmark deques of length 20; movement outlier rejection; shared `gesture_counter`, threshold 10 consecutive frames. Creates `Hand` objects per frame; draws menu, saved points and landmarks, processes right-hand `Pointing`, has `Erase` and right-hand `Fist` placeholders. `drawn_points` is a set of pixel tuples; white circles; final horizontal flip and `q` quit. Preserve loop and conventions with only necessary integration changes. |
| `Hand.py` | `Hand`, `Finger`; `update_landmarks`, `extract_fingers`, `get_landmark_positions`, `get_fingertip_distances`, `get_hand_gesture`, `Finger.get_tip_pos`. Existing classifier uses fingertip/palm ratios and returns `Fist`, `Thumb Up`, `Pointing`, `L`, `Erase`, `Peace`, `Undetermined`. Keep classifier strategy and public methods. |
| `Interactible.py` | `Interactible`, `Menu`; polygon drawing, bounding-box hover tests, timer (default 2 s), progress arc, callback and selected state. Existing two colored rectangles call `print_name`; do not assume working color selection already exists. Reuse menu/callback mechanisms. |
| `recognizer.py` | Separate live-stream prototype, async MediaPipe GestureRecognizer; callback only consumes first gesture/hand despite `num_hands=2`. Not imported by `detector.py`. Preserve as prototype; do not integrate by default or import its top-level camera loop. |
| `hand_landmarker.task`, `gesture_recognizer.task` | Existing model assets; retain. |

### 3.1 Minimal required or conditional integration changes

| Location | Reason / constraint |
|---|---|
| `detector.py`: per-hand aggregation and gesture stability | Shared counter conflates left/right gestures. Maintain independent counters and confirmed gesture state, updated once per hand/frame. Missing hands must be explicitly invalid, not stale. Keep existing recognition method; collect both hands before choosing application action. |
| `detector.py`: `drawn_points` | Pixel tuple set cannot store XYZ, RGB, stable IDs or histories. Adapt existing point insertion/rendering to a new point store; preserve right-hand Pointing semantics and default appearance in webcam mode. Avoid duplicating sources of truth. |
| `detector.py`: frame ordering | Existing points drawn before new point insertion; menu checks inside per-hand loop. New logic must finish per-frame application updates before rendering; run UI interaction once with appropriate current fingertip (or None). Explain these localized changes. |
| `detector.py`: camera acquisition | Add adapter for Gemini alongside original webcam path. Do not force RGB-D dependencies for webcam. Preserve final mirror and `q`; release acquired resources on exit. |
| `detector.py`: `get_avg_landmark_distance` | Observed call uses X for both X and Y (`finger1.x, finger1.x, ...`). If it interferes with tracking, fix locally, test X/Y movement and document. Check existing outlier rejection (zero mean / stale data) and averaging denominator before changing; do not rewrite it without demonstrated need. |
| `Hand.py`: `palm_width` | Currently horizontal separation only; can approach zero during rotation. If rotation tests fail for this reason, use Euclidean pixel distance between the same palm landmarks, keeping classifier ratios/strategy; verify baseline gestures and explain changes. |
| `Interactible.py` | Preserve hover and callback logic; connect commands via application layer, not direct storage mutation. If re-arming controls is needed, implement narrowly and test hover semantics. |

The 10-frame gesture threshold can conflict with 100 ms response (10 frames at 60 FPS ≈167 ms). Keep legacy behavior for unrelated gestures; measure and, if necessary, introduce documented time-based confirmation or a separate configurable transform threshold. Do not silently relax recognition stability. The approved latency target applies to active transformation; activation latency is separately reported.

## 4. Approved TO-BE architecture

Logical components grouped into new architectural packages, with a small integration adapter around existing code. Exact new filenames may adapt to repository conventions; the cluster boundaries and additive-only rule are mandatory.

| Layer | Components | Responsibility |
|---|---|---|
| Integration | Camera Stream Capture, Depth Map Capture | Acquire and synchronize frames, camera calibration, units; hide SDK specifics |
| Application | Image Processing, Gesture Recognizer, Drawing Logic, Transformation Engine | Reconstruct landmarks, recognize gestures, manage drawing/strokes and transformations, route commands |
| Data | Point Storage, Transformation State, Action History | Store independent mode drawings/history, session snapshot, last valid transform |
| Presentation | Spatial Rendering, Interface Generator, Final Image Compositor | Render drawing/occlusions/depth indicator/UI; compose final camera image |

Required architectural clusters (example paths; reuse an already agreed equivalent public path rather than duplicate it):

```text
# Existing files remain in place
 detector.py / Hand.py / Interactible.py / recognizer.py
 extensions/
   contracts.py                 # shared typed contracts, commands, read-only view
   integration/                # camera_adapter.py, rgbd_adapter.py
   application/                # coordinator.py, landmarks_3d.py, palm_gesture.py,
                               # gesture_state.py, drawing_logic.py
     transform/                # pose.py, engine.py, filters.py
   data/                       # drawing_store.py, transform_state.py, history.py
   presentation/               # projection.py, radius.py, occlusion.py,
                               # depth_indicator.py, spatial_renderer.py, compositor.py
     ui/                       # new UI widgets/adapters (team-owned)
 tests/                        # new regression and acceptance tests
```

Add package initializers as needed. Dependency direction: integration produces contracts; application orchestrates data and pure algorithms; presentation consumes read-only snapshots and submits commands through contracts; neither UI nor rendering mutates stores. No import of `detector.py` or `recognizer.py` from a new library because importing opens a camera. `detector.py` remains the entry point; a thin coordinator invoked within its loop owns mode selection and event ordering. Avoid a duplicate main loop.

```mermaid
flowchart TD
  subgraph Integration
    C[Camera Stream Capture]
    D[Depth Map Capture]
  end
  subgraph Application
    I[Image Processing]
    G[Gesture Recognizer]
    L[Drawing Logic]
    T[Transformation Engine]
    A[Application command routing]
  end
  subgraph Data
    P[(Point Storage)]
    S[(Transformation State)]
    H[(Action History)]
  end
  subgraph Presentation
    R[Spatial Rendering]
    U[Interface Generator]
    F[Final Image Compositor]
  end
  C -->|RGB and calibration| I
  D -->|Aligned depth| I
  I -->|Landmarks| G
  I -->|Landmarks and validity| T
  I -->|Fingertip| L
  I -->|Fingertip depth| R
  I -->|Fingertip| U
  G -->|Gestures| A
  A --> L
  A --> T
  L --> P
  L --> H
  P <--> T
  T <--> S
  T --> H
  A <--> H
  A --> P
  P --> R
  S --> R
  C -->|Calibration| R
  D -->|Aligned depth| R
  C -->|RGB| F
  U -->|Commands| A
  A -->|UI state| U
  R -->|Drawing and depth indicator layers| F
  U -->|UI layer| F
```

### 4.1 Feature decomposition

Transformation Engine: Average Palm Normal Vector, Rotation Center Finder, Transformation Parameters Evaluation, Fluctuation Filter (runtime-selectable EMA / One Euro), session lifecycle, application to points, commit. Action History manages undo dispatch and operation records. Spatial Rendering: point source selector (saved vs temporary), Perspective Projection, Radius Generator, Virtual Occlusion, Real-world Occlusion, Depth Scale Renderer, Final Frame Rendering (drawing/indicator layers only). Outer Final Image Compositor merges camera, drawing and interface; no repeated projection or occlusion there.

## 5. Data and interface contracts

These are logical Python contracts; use `dataclass`, NumPy and Enum where helpful, preserving existing public methods. No implicit unit conversions. Internal geometry uses unmirrored camera coordinates; apply horizontal mirror once to the complete final frame, including overlays. Convert OpenCV BGR to RGB at the contract boundary or use explicit adapter; never silently swap colors.

| Structure | Fields and invariants |
|---|---|
| `CameraFrame` | `rgb`: (H,W,3) uint8 RGB; `depth`: (H,W) float32 mm or None; `intrinsics`: (3,3) or None; `timestamp`: monotonic seconds; `mode`: 2D/3D. Depth must align with RGB; invalid depth represented consistently (e.g. NaN). |
| `HandData` | `side`: Left/Right; `landmarks_2d`: (21,2) float pixel coordinates; `landmarks_3d`: (21,3) float mm or None; `gesture`: unchanged legacy gesture label; `is_open_palm`: independent confirmed boolean (optional `Open Palm` diagnostic label); `is_valid`: bool; `valid_landmarks`: (21,) bool for relevant mode. Keep 2D validity separately if needed for gesture detection with missing depth. Return at most one current hand per side; absent hand explicitly missing/invalid. |
| `DrawingData` | `positions`: (N,2) or (N,3) float64; `colors`: (N,3) uint8 RGB; `point_ids`: (N,) unique integers, stable across transforms and Undo. Empty arrays retain correct shape. **No radius field per point.** IDs, colors and positions remain aligned. |
| `TransformationState` | `is_transforming`; `initial_pivot`, `current_pivot`: (d,); `initial_orientation`: (d,d); `initial_points`: (N,d) independent snapshot; `current_transform`, `last_valid_transform`: (d+1,d+1); `temporary_points`: (N,d). Include session mode, point identity, selected filter mode, filter state/last timestamp as needed; initialize/clear atomically. |
| `ActionHistory` | Per-mode LIFO command stack; records `ADD_POINTS`, `DELETE_POINTS`, `TRANSFORM`. Payload contains necessary IDs and coordinates/colors or matrix; see §8. |
| `RenderOutput` | `drawing_layer`, `ui_layer`: (H,W,4) uint8 RGBA; depth indicator may be a separate RGBA layer folded into UI at composition. Use straight alpha consistently; invisible pixels alpha=0. |

| Component | Input → Output |
|---|---|
| Camera Capture | Configuration → CameraFrame or explicit end/error |
| Image Processing | CameraFrame, MediaPipe results → current landmarks/validity for both hands |
| Gesture Recognizer | Landmarks + per-hand stability state → unchanged legacy gesture and independent open-palm signal per side |
| Drawing Logic | HandData, mode, UI commands, DrawingData → point edits and completed action records |
| Transformation Engine | Current hands, mode, DrawingData, TransformationState, timestamp → updated session / commit event |
| Motion Filter | Valid measurements + timestamp + filter state → filtered pose |
| Perspective Projection | XYZ, calibrated intrinsics → UV + validity |
| Radius Generator | Z, global radius configuration → pixel radii |
| Virtual Occlusion | UV, radii, Z, colors → virtual RGB/alpha and Z-buffer |
| Real-world Occlusion | Virtual buffers, aligned real depth → visible drawing RGBA |
| Depth Scale Renderer | Fingertip depth, current visible-source point depths, valid frame depth range → indicator RGBA |
| Interface Generator | Application state, fingertip, existing menu → commands and UI RGBA |
| Final Image Compositor | RGB, drawing RGBA, UI RGBA → final RGB; convert for OpenCV and mirror consistently |

Point storage is the only persistent drawing authority. Transformation preview must not mutate it; renderer selects preview iff a session is active, otherwise stored points. Do not expose mutable aliases of initial snapshots. UI does not write point storage directly.

## 6. Mathematical model

### 6.1 Camera reconstruction

Stationary camera; optical center origin; X right, Y down, Z forward in unmirrored image coordinates. Use calibrated aligned/rectified depth and color intrinsics, not relative model Z. For depth Z in mm:

```
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
u = fx * X / Z + cx
v = fy * Y / Z + cy
```

Validate finite positive depth, image bounds, calibration and timestamps. Do not silently substitute zero or a stale measurement. If needed, use a small robust neighborhood for landmark depth with discontinuity rejection; configuration and validation must be documented. Required hand points with invalid depth cannot define a valid 3D pose. Do not silently fall back to 2D coordinates in a 3D drawing. Depth alignment/distortion/scale depend on actual Gemini model and SDK; discover rather than invent.

### 6.2 Virtual wheel in 3D

For left and right open palms, use consistent anatomical centers `P_L`, `P_R`. Implementation default: centroid of palm landmarks 0,5,9,13,17 in metric coordinates; this choice is proposed, not explicitly approved, and should be documented/verified. Both hands contribute equally.

```
C = (P_L + P_R) / 2
ex = normalize(P_R - P_L)
nL = normalize(cross(L5 - L0, L17 - L0))  # apply anatomical sign
nR = normalize(cross(R5 - R0, R17 - R0))  # apply anatomical sign
n = normalize(nL + nR)
ey = normalize(cross(n, ex))
ez = cross(ex, ey)
Q = column_stack(ex, ey, ez)
```

Use consistent anatomical sign conventions so both normals correspond to the back of their respective hands; test left/right handedness and continuity, do not blindly flip by camera-facing direction every frame. Preserve physical rotation through camera-facing transitions. Reject coincident palm centers, degenerate cross products, near-canceling normals, near-parallel `n`/`ex`, nonfinite measurements, and implausible discontinuities. Use configurable tolerances with recorded units and tests. Q must be orthonormal, determinant +1. A line between hands alone cannot capture roll around that line; the normal supplies the missing orientation information. Actual 3D roll accuracy depends on reliable depth/hand geometry.

At gesture activation store C0, Q0 and P0 for all points. For each valid subsequent frame:

```
R = Qt @ Q0.T
b = Ct - R @ C0
Pt = (P0 - C0) @ R.T + Ct  # row-vector NumPy representation
T = [[R, b], [0, 0, 0, 1]] # block notation, 4x4
```

Equivalent column-vector formula: `Pt = R @ (P0 - C0) + Ct`. Recompute from original session points, not from previous preview, to avoid accumulation drift. T is a rigid SE(3) transform. Distances and colors/IDs remain invariant. Separation of palms does not change scale.

### 6.3 2D wheel

Use same center definition in pixel coordinates, normalized left-to-right vector `ex=(a,b)`, `ey=(-b,a)`, `Q=[[a,-b],[b,a]]`. Apply the same relative rotation and translation formulas in 2D with 3×3 homogeneous transform. Reject coincident hands. No perspective, depth-based scaling or real-world depth occlusion. Coordinate convention is y-down before final mirror, so verify apparent direction with actual display rather than adding arbitrary sign changes.

### 6.4 Filtering

Both EMA and One Euro Filter MUST be implemented and selectable at runtime, with EMA as the initial default. Expose `SET_FILTER_MODE(EMA|ONE_EURO)` and selected mode in the UI read-only state. A visible selector/toggle is required; UI appearance belongs to the UI team. Keyboard fallback is optional. Do not replace the legacy gesture classifier or its outlier buffer with either filter.

- Filter valid pose centers and orientations in the transformation cluster. EMA: `alpha = 1 - exp(-dt/tau)`; linear interpolation of center. One Euro: smooth the measured derivative with cutoff `d_cutoff`, compute `fc = min_cutoff + beta * abs(filtered_velocity)` (vector speed norm for translation, angular speed for rotation), `alpha = 1/(1 + 1/(2*pi*fc*dt))`; low-pass pose with adaptive alpha. Document separate translation and angular parameters/units (Hz, seconds, mm or px, radians). Use positive cutoffs and monotonic timestamps; reject invalid/nonpositive dt safely.
- Orientation uses shortest-angle interpolation in 2D and hemisphere-consistent quaternion interpolation (SLERP or normalized lerp) in 3D. For adaptive angular velocity use relative rotation angle / dt, not raw quaternion component differences. Always preserve orthogonality and determinant +1. Do not independently smooth matrix entries without re-orthonormalization.
- Filter selection during an active gesture: proposed conservative policy is to queue the requested selection until the current gesture commits; UI exposes both active and pending mode. At session end, apply pending mode and reset filter state; next session starts with identity preview. When inactive, selection takes effect immediately. No jumps, history entries, or geometry edits from selection itself. No mid-session filter migration required.
- Invalid frames never contaminate filter state. Reset at activation, end, camera mode switch. Measure both settings against jitter/latency targets, document parameters, report tradeoffs; keep EMA and One Euro available regardless of which performs better. Existing tracking outlier buffer can add latency; profile before altering it.

### 6.5 Additive open-palm recognition

New `application/palm_gesture.py` recognizes an extended open hand from existing 21 landmarks (e.g. scale-normalized finger joint angles/extension for index through pinky; thumb policy configurable). Do not require wide finger spread or camera-facing palm, since rotation changes orientation. Use finite, nondegenerate measurements and validate near edge-on poses. Palm detection is a separate signal (`is_open_palm`, debounced independently per side) consumed by the new application coordinator; retain the raw legacy gesture label and classifier implementation untouched whenever possible. A palm-only extension may expose `Open Palm` for diagnostics, but must not overwrite legacy labels or change how old gestures are classified. Resolve new transform activation before drawing/erase only when both confirmed palms and valid pose are present; single open palm must not activate transform. Calibrate thresholds using representative open/closed/pointing/erase and rotated-palm samples; no invented accuracy claims. Loss of either hand bypasses debounce and commits immediately; confirmed departure from open-palm gesture commits; unreliable geometry with both hands still present holds last valid preview.

## 7. Control flow and state management

One iteration processes one camera frame, never a whole user gesture. No blocking inner loops waiting for release. Rendering occurs every valid color frame, even without hands. Initial camera calibration and session setup occur before loop, refresh on configuration change.

```mermaid
flowchart TD
  S([Start]) --> INIT[Initialize camera, stores, histories, state]
  INIT --> C[Capture next frame]
  C --> V{Valid color frame?}
  V -- No --> ERR[Handle failure or exit safely]
  V -- Yes --> I[Image Processing]
  I --> G[Recognize both hands]
  G --> U[Collect UI and keyboard commands]
  U --> A[Apply command policy and finalize pending actions as needed]
  A --> T{Two open palms OR is_transforming?}
  T -- Yes --> TE[Transformation Engine: one frame]
  T -- No --> D{Drawing or erase gesture?}
  D -- Yes --> DL[Drawing Logic: one frame]
  D -- No --> E[Finalize pending stroke if needed]
  TE --> R[Spatial Rendering]
  DL --> R
  E --> R
  R --> UI[Interface Rendering]
  UI --> F[Compose and display]
  F --> Q{Quit?}
  Q -- No --> C
  Q -- Yes --> END([Release resources])
  ERR --> END
```

Keyboard events may be collected at the existing `waitKey` point and consumed next iteration. Do not rely on a platform-specific Ctrl+Z key code without verification. Preserve `q`. Handle camera loss by finalizing valid pending operations before shutdown when appropriate.

### 7.1 Transformation Engine lifecycle

| Active before frame | Input | Action | Active after frame |
|---|---|---|---|
| False | Two confirmed open palms, valid pose | Finalize any stroke; snapshot, initialize filter and identity T; highlight frame | True |
| False | No valid two-open-palm gesture | No transform | False |
| True | Both palms open, valid pose | Update filter and T; compute temporary points from snapshot | True |
| True | Confirmed release OR one hand missing | Commit last valid preview once; append one transform command (if nontrivial); clear state/highlight | False |
| True | Both hands visible but geometry/depth invalid | Do not update T; keep last valid preview; show invalid tracking if practical | True |

The user explicitly chose **commit on loss of one hand**, not pause/resume. Invalid geometry with both hands still present is handled differently (hold last valid preview); this is an implementation default consistent with the earlier requirement to reject bad measurements. Missing hand ends the session even when a debounced gesture was previously Open Palm. When reacquired, start a new session from the committed drawing; never reuse stale initial pose. A first-frame invalid pose cannot activate transformation. No action history entry for identity/no-op sessions. Highlight border on activation and while session active, remove at end. A new point must not be added during a transform or on its commit frame.

```mermaid
flowchart TD
  A([Transform step]) --> B{Active?}
  B -- No --> C{Two open palms and valid pose?}
  C -- Yes --> D[Snapshot drawing and C0/Q0; initialize selected filter and identity T]
  C -- No --> X([Return])
  D --> X
  B -- Yes --> E{Release or missing hand?}
  E -- Yes --> F[Commit last valid points; record command; clear state]
  F --> X
  E -- No --> G{Valid pose?}
  G -- No --> X
  G -- Yes --> H[Filter; compute C/Q, R/T, preview from P0]
  H --> I[Store last valid transform and preview]
  I --> X
```

### 7.2 Drawing and commands

Right index `Pointing` adds a point at the current valid fingertip, with current color (white default unless existing approved UI behavior specifies another). One uninterrupted drawing gesture is one stroke action; additions are visible immediately, but the history entry is finalized at gesture end, hand loss, command, transform start or mode switch. Preserve existing sampling behavior unless profiling/testing supports a narrow improvement. No artificial stroke interpolation required. Invalid depth: skip that sample. Erase/delete commands remove points through Drawing Logic and record exact removed data; existing Erase branch is a placeholder, so the eraser hit radius/selection behavior is not yet fixed. Conservative default: local fingertip eraser in current mode using a documented configurable radius in px/mm; if existing UI has a deletion command, reuse its semantics. Do not add a wholesale UI redesign. Keep existing menu gestures and hover interactions; explicit UI selection should not accidentally create drawing points in its hitbox (proposed integration default).

Command priority default: quit/mode switch/Undo before new drawing/transform update. On mode switch, finalize stroke or commit last valid transform for old mode, clear session/filter, then load new mode's independent store and history. If acquisition changes, discard old-mode samples for edits; acquire new frame/calibration before accepting input. On Undo while a stroke or transform is active, finalize it then undo that action atomically and suppress drawing/transform until gesture release to prevent immediate reactivation (proposed deterministic default). UI callbacks enqueue commands, not mutate store directly. Avoid conflicting simultaneous operations.

### 7.3 Shared UI command contract (normative)

`AppCommand`: kind `SET_MODE`, `SET_FILTER_MODE`, `SET_COLOR`, `UNDO`, `DELETE_POINTS` (explicit selection IDs only if supported), `QUIT`; payload validated by core. UI may request commands; it never implements their effects. `UiState`: mode, active/pending filter, current color, `is_transforming`, tracking status, point count, `can_undo`, camera availability, optional diagnostic text. Read-only snapshot, no writable array aliases. `submit(command)` queues exactly once per deliberate activation; `get_ui_state()` returns immutable data. The coordinator consumes commands in a deterministic frame-boundary order, publishes state after updates. No UI import of private core internals; expose the shared contract in `extensions/contracts.py` or a jointly agreed equivalent. See companion integration specification for detailed ownership, coordinate and lifecycle rules. Core may provide a UI hit-test callback that reports pointer capture before drawing; it must not write geometry. UI rendering stays outside transformation and camera processing. Filter switches are configuration, not Undo operations.

## 8. Full command history / Undo

Approved: command history, independent per mode, undo whole continuous stroke, Ctrl+Z. No requirement for Redo or disk persistence. Maintain LIFO stack and store operation payloads:

| Command | Record | Undo |
|---|---|---|
| `ADD_POINTS` | All IDs added during one continuous stroke (and point data if needed) | Remove exactly those IDs |
| `DELETE_POINTS` | Removed IDs, original positions and colors, original order/index if relevant | Restore exact removed records |
| `TRANSFORM` | Committed full homogeneous T and affected point IDs | Apply T inverse to affected points |

`T_inv = [[R.T, -R.T @ b], [0, ..., 1]]`. Use float64; allow bounded floating error, no rounding to screen pixels in storage. Undo does not create an additional history entry. Empty history is a safe no-op. No deletion of invisible/occluded points. Each transform is one command, never one per frame. IDs cannot be reused in a way that breaks undo. Group continuous erasing into one action (implementation default). If memory constraints require limiting history, report and obtain approval; do not silently discard history. Full history here means all completed edit actions during the current run for each mode.

## 9. Spatial rendering

Select `temporary_points` if session active, otherwise persistent points; use corresponding IDs/colors. Radius is **not part of point geometry**. Use global render constant `k` with units px·mm, `r_px = k/Z` for 3D, and fixed radius in 2D (preserve baseline appearance). A physical interpretation is `k=f*r_world` but there is no per-point physical radius field. Choose/document k by matching desired display size at a reference depth, not by storing a radius with each point. Clamp or clip extreme rendering footprint for near-plane safety, not geometry; report defaults. Cull nonfinite coordinates and Z<=0, safely clip partially off-screen points. Keep colors invariant with depth.

3D: project valid points and generate radii as separate operations. Rasterize each virtual point footprint into a per-pixel virtual Z-buffer (nearest Z wins) and corresponding color/alpha. Compare aligned real-world depth with virtual Z per pixel; hide only pixels where valid real depth is closer by a configurable tolerance. Treat point footprint as a constant-depth disk (implementation default). Equal depth/ties use deterministic rule. Invalid real depth policy proposed: leave virtual pixel visible (no evidence of occlusion), flag invalid depth coverage in diagnostics; never remove stored point. Test partial occlusion and crossing objects. 2D: fixed radius and normal drawing order; no metric occlusion or projection. Preserve drawing even with hands absent.

Depth Scale Renderer (3D only): vertical side gauge spanning 0 to farthest valid depth in current frame. Fill according to current index fingertip Z, show numeric depth label near fingertip, and mark depths of stored or preview points (current transformed coordinates, not stale values). Gauge is a depth indicator, not depth image or color mapping. Mark only valid positive depths; clip out-of-range markers consistently, handle empty/invalid range safely; if finger missing, hide current finger indicator but preserve drawing marks where range valid. Gauge normalizes depth only for display; radius uses absolute metric depth. No depth-dependent color changes.

```mermaid
flowchart TD
  A[Select persistent or preview points] --> B{3D mode?}
  B -- No --> C[Fixed-radius 2D rendering]
  B -- Yes --> D[Perspective Projection]
  B -- Yes --> E[Radius Generator]
  D --> F[Virtual Occlusion / Z-buffer]
  E --> F
  F --> G[Real-world Occlusion]
  B -- Yes --> H[Depth Scale Renderer]
  G --> I[Generate drawing/indicator layers]
  H --> I
  C --> I
  I --> J[Return layers to compositor]
```

Final Image Compositor blends camera RGB, drawing and UI/indicator layers in that order; existing hand landmarks can be part of UI overlay. Use alpha correctly, preserve opaque UI where required. Apply final horizontal mirror exactly once; align hit tests, hand coordinates, rendered points and real depth before flip. Draw readable text in display space or counter-mirror text so labels are not backwards. Do not use mirrored coordinate math for physical camera reconstruction.

## 10. Acceptance tests (approved)

Implement automated mathematical, state, history, rendering and synthetic camera tests where possible; manual end-to-end hardware tests separately. Each test has Given/When/Then and records actual outcome. IDs are stable. Test with deterministic synthetic poses and arrays before live camera integration.

### Transformation

| ID | Given / When | Then |
|---|---|---|
| TR-01 | Drawing present, two valid open palms first detected | Snapshot initialized, preview identical to drawing, active border on |
| TR-02 | Active, rotate wheel by known angle | Points rotate according to R about initial center; test 2D and known 3D axes |
| TR-03 | Active, translate both palms equally | Points translate by Ct-C0, orientation unchanged |
| TR-04 | Active, simultaneous rotation/translation | Matches analytical rigid transform |
| TR-05 | Change palm separation only with center and basis fixed | No scale or deformation |
| TR-06 | Release after valid transformation | Last valid preview committed once; border off; one history record |
| TR-07 | One hand disappears while active | Last valid preview committed once; session inactive, no stale pose |
| TR-08 | Stationary hands, measured noise | Angular jitter within approved target; measure latency too |
| TR-09 | Activate again after commit | No jump; new session uses current drawing |
| TR-10 | Rigid transform many points | Pairwise distances preserved within float tolerance; Q orthogonal, det +1 |

### Spatial rendering

| ID | Given / When | Then |
|---|---|---|
| SV-01 | Valid positive depth decreases | Display radius increases (outside safety clamp) |
| SV-02 | Valid positive depth increases | Display radius decreases |
| SV-03 | Same point at different depth | RGB color unchanged |
| SV-04 | Two virtual footprints overlap at different Z | Nearest wins per overlapping pixel |
| SV-05 | Real object nearer than virtual point on subset of footprint | Only covered pixels hidden, stored data unchanged |
| SV-06 | Real object farther than virtual point | Virtual point remains visible |
| SV-07 | Fingertip depth changes | Gauge fill and numeric depth follow current measurement |
| SV-08 | Drawing rotates in 3D | Gauge point markers use updated preview depths |
| SV-09 | Hands absent | Drawing stays visible |
| SV-10 | Point moves behind camera / nonpositive Z | No rendering or division by zero, data retained |

### Action history

| ID | Given / When | Then |
|---|---|---|
| AH-01 | Draw one continuous stroke, Ctrl+Z | Entire stroke removed, earlier points intact |
| AH-02 | Rotate then Undo | Previous geometry/orientation restored within tolerance |
| AH-03 | Translate then Undo | Previous position restored |
| AH-04 | Delete points then Undo | Exact IDs/coordinates/colors restored |
| AH-05 | Mix add/delete/transform actions then repeated Undo | Reverse chronological order; correct drawing after each Undo |
| AH-06 | Empty history, Ctrl+Z | Safe no-op |

### Modes

| ID | Given / When | Then |
|---|---|---|
| OM-01 | Webcam without depth | 2D drawing works without Gemini dependency |
| OM-02 | 2D wheel gesture | One rotational and two translational DOF |
| OM-03 | Calibrated Gemini or synthetic aligned RGB-D | Metric XYZ reconstructed correctly; hardware validation separately |
| OM-04 | 3D wheel poses including roll about hand axis | All six rigid-body DOF represented |
| OM-05 | Draw in both modes and switch repeatedly | Independent drawings and histories persist |
| OM-06 | 2D mode | No metric projection, depth gauge or real-world depth occlusion |

### Additional safeguards and regression checks (derived from approved behavior and preservation constraint)

| ID | Test | Expected |
|---|---|---|
| RG-01 | Run baseline webcam drawing/menu/landmarks/quit | Existing behavior retained except explicitly documented approved changes |
| RG-02 | Both hands with distinct gestures, different detector result order | Per-hand classification independent; one update per frame |
| RG-03 | Missing depth, coincident palm centers, canceled normals, NaNs, out-of-frame pixels | No corrupt points, invalid transforms or crash; last valid state policy respected |
| RG-04 | Repeated 2D/3D transformations and Undo on known data | No unintended point ID/color changes; no cumulative preview drift |
| RG-05 | Mirrored presentation with asymmetric synthetic depth/point/UI pattern | Occlusion, input position and screen overlay align; text legible |
| RG-06 | Active stroke/transform with Undo or mode switch | Deterministic finalization, correct mode history, no immediate accidental reactivation |
| RG-07 | No camera / SDK absent / all invalid depths | Clear diagnostic, webcam path works if available; no fabricated depth |
| RG-08 | Review diff of original files | Every modified block justified and commented in English; unrelated code unchanged |

### New revision acceptance checks

| ID | Given / When | Then |
|---|---|---|
| PAL-01 | Two open palms, valid pose | Start combined rotate/translate session; border on |
| PAL-02 | One palm or two fists only | No new transform; legacy labels still recognized |
| PAL-03 | Palms rotate / translate / release / lose hand | TR-02 through TR-10 hold with new gesture; commit once |
| PAL-04 | Open palm edge-on or close to legacy gesture | No classifier rewrite; verify palm discrimination and report failures |
| FIL-01 | Select EMA then One Euro while idle | Selected strategy changes, status reflects it, no geometry change |
| FIL-02 | Select other filter during transform | Request shown pending; apply after commit, no preview jump or extra history |
| FIL-03 | Both filters, synthetic and live stationary/moving poses | Proper rotations, finite results, measure latency/jitter separately |
| UI-01 | UI issues commands and renders overlays | Core owns all mutations; read-only state; no repeated action per hover |
| UI-02 | UI theme/layout changes | Existing gesture, transform, history, depth and mirror tests still pass |
| ARC-01 | Inspect diff and paths | All new feature logic in new clustered files; only indispensable localized legacy changes with comments and rationale |

### Non-functional targets (explicitly approved by user)

| Metric | Target |
|---|---:|
| Frame rate | >= 60 FPS |
| Active transformation reaction latency | <= 100 ms |
| Angular jitter for stationary hands | <= 1 degree |
| Test drawing size | 10,000 points |

These are targets, not verified device capabilities. Measure both filter modes on 10,000 points with full capture/recognition/transform/render/display pipeline, at actual resolution and camera rate, in both modes. Proposed repeatable protocol: warm up, measure at least 30 s, report mean FPS and p95 frame time, dropped frames, resolution, device/SDK, CPU/GPU and settings; do not count repeated old frames as new camera frames. 60 FPS implies ~16.67 ms average frame budget. Report capture limitation separately from processing throughput. Measure active motion-to-display latency using timestamped synthetic step and, when hardware is available, external observation for true end-to-end latency; report p95 and max, distinguish activation debounce. Measure angular jitter over stationary interval (proposed 10 s after settling) as max relative rotation angle from reference settled orientation, plus RMS; for 3D use `acos(clip((trace(R_ref.T @ R_t)-1)/2,-1,1))`. Report degrees. Synthetic numeric checks may use `atol=1e-8` for rotation orthogonality and `atol=1e-6` coordinate units plus appropriate relative tolerance; justify scale-dependent tolerances. Measurement details are proposed engineering defaults, not separately approved values. If target missed, profile bottleneck, optimize locally without reducing correctness, and report actual measurements; never claim pass without evidence.

## 11. Implementation sequence (agent execution, not new design stages)

1. Inspect repository and baseline; record environment, actual entry point, dependencies, known issues and preexisting test failures. Do not import camera-opening prototypes just to run unit tests. Use isolated pure modules for tests.
2. Add data contracts, independent stores and command history with unit tests; preserve old drawing path until adapter is ready.
3. Implement/test 2D pose, both selectable filters, state and rigid transform in new module; integrate two-hand state in existing main loop using small commented edits. Verify webcam regression and Undo.
4. Add camera adapter and metric reconstruction; use synthetic aligned RGB-D fixtures first. Determine actual Gemini model, SDK/version, calibration, depth units, alignment, supported frame rates; keep hardware-specific code isolated and optional.
5. Implement/test 3D pose and transforms, then rendering/occlusions and depth gauge; integrate additive layer composition and existing menu controls. Maintain 2D compatibility.
6. Run acceptance and regression tests; profile 10,000 points. Prefer vectorized NumPy and efficient rasterization, avoid unnecessary copies/allocations, keep original APIs and behavior. Report actual outcomes and hardware blockers.
7. Deliver minimal reviewable diff, documentation and tests. No unrelated refactor. If hardware is unavailable, deliver working synthetic tests and clearly identify pending live checks.

## 12. Deliverables and definition of done

- Updated project code with existing files preserved and localized commented integrations; additive modules for new features.
- `IMPLEMENTATION_NOTES.md` containing change log, decisions, assumptions, dependencies, exact run/test commands for both modes, known limitations, and configuration descriptions.
- Automated tests with stable IDs or traceability to §10, synthetic fixtures, reproducible benchmark script/procedure, manual hardware checklist.
- Final report: files changed/added; summary of each existing-code change and rationale; PASS/FAIL/NOT RUN for every acceptance ID; measured FPS/latency/jitter; remaining blockers; instructions for launching webcam and Gemini modes.
- All functional tests pass or explicitly documented as blocked; performance targets assessed honestly. No approval claim for untested hardware. Preserve teammates' work and original behavior beyond approved extensions.

## 13. Open implementation details / explicitly disclosed defaults

The earlier architectural decisions and acceptance targets are approved; this revision incorporates explicit new requirements and labels additional integration choices as defaults. The following are not established by physical tests or explicit user decisions: exact Gemini model and SDK, calibration/alignment/available FPS, hardware performance, exact EMA and One Euro constants and validity thresholds, palm-center landmark centroid, occlusion tolerance and invalid-depth policy, rendering near-plane/radius constants, two-open-palms combined-gesture interpretation, deferred filter switching during active gestures, exact open-palm thresholds, mode/filter-switch UI and eraser hit radius, command conflict ordering, hover/drawing exclusion, exact benchmark protocol. Use the conservative defaults stated above, document and test them; do not invent hardware specifications or expand scope. Escalate only if an unresolved detail blocks correct implementation or would require changing the agreed architecture or existing unrelated behavior.

**Final instruction to coding agent:** implement the approved design as an extension of the actual existing repository. The specification's component names describe responsibilities, not a mandate to replace working code. Preserve the teammates' code, make every unavoidable alteration transparent, and demonstrate correctness by tests rather than by a rewrite.
