# Team integration specification — UI / spatial core boundary

**Revision 2 | For teammates and their coding agents | Read with `SPECIFICATION.md` (revision 2).**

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

This is a protection and integration contract, not a request to rewrite the program. The AS-IS part below is based on static inspection of the supplied `detector.py`, `Hand.py`, `Interactible.py`, `recognizer.py`; the TO-BE part describes the required extension, not a claim that it already exists in the team's current branch. Inspect the live branch before editing. The division is by responsibility, not proven individual authorship.

## 1. Ownership and change control

| Area | Existing implementation | New responsibility / owner |
|---|---|---|
| Camera capture, MediaPipe | `detector.py`, hand_landmarker.task | Core: optional Gemini adapter, alignment and metric reconstruction; keep webcam working |
| Hand geometry and gestures | `Hand.py`, `Finger`, ratio classifier | Core: additive open-palm detection, per-hand state; legacy classifier preserved |
| Application loop, 2D drawing | `detector.py`, `main_loop`, `drawn_points` | Core: thin per-frame coordination, drawing store/history, transformations |
| Interaction widgets | `Interactible.py`: `Interactible`, `Menu` | UI team: new widgets/layout/visual style and command adapters; preserve existing interaction semantics unless explicitly agreed |
| Spatial rendering | baseline white OpenCV circles in `detector.py` | Core: 2D/3D projection, depth-dependent radius, occlusion, depth gauge |
| Final display | `cv2.flip`, `cv2.imshow`, `cv2.waitKey` | Core: frame composition; UI supplies overlay only |
| Prototype | `recognizer.py`, gesture_recognizer.task | Preserve separately; not a dependency of main application |

**Hard rules:** all new feature logic belongs in new files under architectural clusters (`extensions/integration`, `application`, `application/transform`, `data`, `presentation`, `presentation/ui`, shared `contracts.py`). Keep original filenames and logic. Only an indispensable hook or architecture-mandated narrow fix can touch a legacy file. Each modified logical block in a legacy file must carry a detailed English comment with old behavior, reason, change and preserved behavior, plus requirement ID. No wholesale rewrite, replacement classifier, mass reformat, new event loop, camera restart, unapproved API changes or loss of teammates' uncommitted changes. Record every exception in `IMPLEMENTATION_NOTES.md`. No assumptions that the target implementation is already installed. Coordinate changes to the shared contract with both owners; work in isolated branches and review small diffs before merge.

UI team can change presentation of menus, icons, labels, colors, layout and add widgets in `presentation/ui`; it must not implement transformation math, point storage, history, gesture classification, filters, depth capture or z-buffer logic. The spatial core must not redesign UI or directly manipulate UI widget internals. Shared files and entry point are joint review areas; add a thin hook, not two competing implementations.

## 2. AS-IS: detailed existing flow

`detector.py` opens camera 0 and initializes a MediaPipe hand landmarker at module level (requested 840×480, max two hands). Do not import this module from library code/tests merely to obtain a function. `recognizer.py` is another independent prototype, not called by `main_loop`.

```mermaid
flowchart TD
  A([Run detector.py]) --> B[Open webcam 0; request 840x480; initialize HandLandmarker]
  B --> C[main_loop: create yellow/green Interactible objects and Menu]
  C --> D[Create left/right deques length 20; shared gesture counter; drawn_points set]
  D --> E[cap.read]
  E --> F{Frame valid?}
  F -- No --> ZZ[destroyAllWindows]
  F -- Yes --> G[BGR to RGB; MediaPipe detector.detect]
  G --> H[Menu.draw_interactibles on BGR frame]
  H --> I[Draw previously stored white circles]
  I --> J{Hands found?}
  J -- No --> V[Horizontal flip]
  J -- Yes --> K[Create Left and Right Hand objects for current frame]
  K --> L{Next hand result?}
  L -- No --> V
  L -- Yes --> M[Choose Hand and corresponding position deque by handedness]
  M --> N{Deque full?}
  N -- No --> O[Append measured landmarks]
  N -- Yes --> P[Compare current motion with historical average]
  P --> Q{Distance >= 10 times mean?}
  Q -- Yes --> R[Use last saved landmarks]
  Q -- No --> O
  R --> S[Hand.update_landmarks; draw landmarks]
  O --> S
  S --> T[Hand.get_hand_gesture; update shared counter; confirm at 10]
  T --> U{Right hand and Pointing?}
  U -- Yes --> U1[Get index Finger and add pixel tuple to set]
  U -- No --> U2[Erase and right Fist branches are pass; finger None]
  U1 --> U3[Menu.check_interactions]
  U2 --> U3
  U3 --> L
  V --> W[imshow Camera Feed]
  W --> X{waitKey q?}
  X -- No --> E
  X -- Yes --> ZZ
  ZZ --> END([End])
```

### 2.1 Existing gesture and UI logic: preserve

- `Hand.update_landmarks` extracts five fingers and palm landmarks 0,5,9,13,17. `get_fingertip_distances` computes pixel distances; horizontal palm width normalizes ratios. `get_hand_gesture` recognizes `Fist`, `Thumb Up`, `Pointing`, `L`, `Erase`, `Peace` or `Undetermined` using its existing ratio decision tree. `Finger.get_tip_pos(height,width)` returns integer pixel coordinates. Do not edit thresholds or replace the decision tree to introduce Open Palm. Add an independent detector receiving the same landmarks.
- `Menu.draw_interactibles` paints each polygon in fill/hover color. `Menu.check_interactions` uses the index fingertip and bounding box with default tolerance 5 px. Missing finger clears hover timers. While inside an unselected element it starts a timer and draws progress arc; after default 2 s calls `action(name)` and sets `is_selected=True`. Current two rectangles only call `print_name`; they do not set drawing color. Selection currently does not re-arm automatically. A new repeatable selector may wrap this mechanism or narrowly adapt it; do not silently change old semantics.
- Existing limitations: shared gesture counter across both hands, recreated hand objects each frame, XY distance helper uses X twice, horizontal-only palm width, points render before insertion, menu interaction happens per detected hand and is skipped when none detected. These are static observations, not permission for unrelated fixes. Per-hand confirmation and once-per-frame arbitration are necessary integration changes; other corrections require demonstrated architectural need and regression tests.
- `recognizer.py` opens separate 640×480 camera and async recognizer at import; callback stores only first gesture/hand's landmarks. It flips, overlays label and hand connections, displays, exits on q. Do not import, replace or combine it with the active entry point by default.

## 3. TO-BE: full application flow

The new main flow keeps the original capture/detect/display structure and delegates new behavior to modules. It is intentionally single-frame driven; nothing blocks while waiting for a user to release a gesture. A command received by `waitKey` after display may be applied on the next frame.

```mermaid
flowchart TD
  S([Start existing entry point]) --> INIT[Initialize selected camera; mode stores and histories; EMA default; UI]
  INIT --> CAP[Capture RGB or aligned RGB-D frame]
  CAP --> OK{Valid color frame?}
  OK -- No --> FAIL[Report loss; finalize valid pending action; release resources]
  OK -- Yes --> MP[Existing MediaPipe landmarker]
  MP --> H[Existing Hand and Finger extraction; existing tracking logic]
  H --> G[Legacy gesture recognition for both hands; additive open-palm signal]
  G --> XYZ{3D mode?}
  XYZ -- Yes --> DEP[Depth sampling and calibrated XYZ reconstruction; validity]
  XYZ -- No --> XY[Pixel XY landmarks; no fake depth]
  DEP --> AGG[Aggregate both current hands; per-hand stable gestures and missing flags]
  XY --> AGG
  AGG --> HIT[UI hit-test and existing hover interaction once; enqueue commands]
  HIT --> CMD[Coordinator consumes commands: quit/mode/undo/filter/color/delete]
  CMD --> EXIT{Quit requested?}
  EXIT -- Yes --> FAIL
  EXIT -- No --> SUP{Command suppressed gesture edits this frame?}
  SUP -- Yes --> SEL
  SUP -- No --> T{Two confirmed open palms OR active transform?}
  T -- Yes --> TE[Transformation step: start/update/commit/hold]
  T -- No --> DRAW{Valid drawing or erase gesture and not UI-captured?}
  DRAW -- Yes --> DL[Drawing Logic adds/deletes points; group continuous action]
  DRAW -- No --> FIN[Finalize pending stroke/erase if ended]
  TE --> SEL[Select preview iff active; otherwise saved points]
  DL --> SEL
  FIN --> SEL
  SEL --> R{3D mode?}
  R -- No --> R2[Fixed-radius 2D drawing layer]
  R -- Yes --> PROJ[Project XYZ to UV; compute radius k/Z]
  PROJ --> Z[Virtual per-pixel Z-buffer]
  Z --> OCC[Real-world aligned depth occlusion]
  OCC --> SCALE[Depth gauge and fingertip label]
  R2 --> STATE[Publish read-only UI state]
  SCALE --> STATE
  STATE --> UI[UI team renders RGBA overlay; core supplies depth/active status]
  UI --> COMP[Composite camera + drawing + indicators + UI]
  COMP --> MIRROR[Mirror consistently; readable text; display]
  MIRROR --> KEY[Poll keys; enqueue next commands]
  KEY --> CAP
  FAIL --> END([End])
```

If a camera mode switch changes acquisition geometry, invalidate the old frame for edits, acquire from the new mode and rebuild calibration/hit-test geometry before processing. The core must not interpret old-mode landmarks as new-mode coordinates.

### 3.1 Transformation subflow (core only)

```mermaid
flowchart TD
  A([One transform step]) --> B{Active?}
  B -- No --> C{Both open palms confirmed and valid pose?}
  C -- No --> X([Return])
  C -- Yes --> D[Finish stroke; snapshot P0 C0 Q0; initialize selected filter; identity preview; border on]
  D --> X
  B -- Yes --> E{Hand missing or confirmed gesture ended?}
  E -- Yes --> F[Commit last valid preview once; push nontrivial transform command]
  F --> CL[Clear session and border; apply pending filter selection]
  CL --> X
  E -- No --> V{Valid pose and timestamp?}
  V -- No --> HOLD[Hold last valid preview; report invalid tracking]
  HOLD --> X
  V -- Yes --> G[Compute center and basis; filter using EMA or One Euro]
  G --> H[Compute R and T; apply to initial snapshot, not previous preview]
  H --> I[Publish last valid preview and transform]
  I --> X
```

Two open palms replace both fists for the combined rotate/translate session (design interpretation in revision 2). Fists and one palm alone do not start a transform. Loss of one hand ends session; invalid geometry with both hands still present holds last valid preview. No simultaneous drawing during active session or commit frame. No scaling.

### 3.2 Commands / UI interaction subflow

```mermaid
flowchart TD
  A[UI or keyboard event] --> B[Hit-test in consistent coordinates; deliberate activation]
  B --> C[Submit typed command to queue]
  C --> D[Core validates at frame boundary]
  D --> E{Command accepted?}
  E -- No --> F[Publish diagnostic; keep state]
  E -- Yes --> G{Kind}
  G -- SET_MODE --> H[Finalize old action; switch independent store/history; reset session]
  G -- SET_FILTER_MODE --> I{Transform active?}
  I -- Yes --> J[Record pending filter mode until commit]
  I -- No --> K[Select strategy; reset filter]
  G -- UNDO --> L[Finalize active edit if needed; undo last command; suppress until release]
  G -- SET_COLOR --> M[Update color for future points]
  G -- DELETE_POINTS --> N[Core deletes selected IDs and records history]
  G -- QUIT --> O[Finalize and shut down safely]
  H --> P[Publish UiState]
  J --> P
  K --> P
  L --> P
  M --> P
  N --> P
  F --> P
```

## 4. Shared public contract (target, not existing signatures)

Single shared definition in `extensions/contracts.py` or existing equivalent agreed by both teams. The UI adapter can be given callbacks `submit(command)` and `get_ui_state()`; the UI must not import `detector.py` or core internals. Use immutable dataclasses/enums or equivalent; no mutable references to stored positions. Exact code signatures must be coordinated; the following payloads and semantics are normative.

| Command | Payload | Core semantics |
|---|---|---|
| `SET_MODE` | `2D` or `3D` | Switch independent drawing/history, preserve both, reset session; report unavailable hardware |
| `SET_FILTER_MODE` | `EMA` or `ONE_EURO` | Idle: apply now; active: queue latest requested mode until commit; no geometry edit |
| `SET_COLOR` | RGB triple, 0..255 | Future point color only; existing colors unchanged |
| `UNDO` | none | Undo last completed edit in current mode; whole stroke; Ctrl+Z routes here |
| `DELETE_POINTS` | explicit current-mode point IDs, if selection supported | Core validates IDs, records deleted data, never mutate from UI |
| `QUIT` | none | Safe shutdown; retain existing q shortcut |

`UiState`: `mode`, `filter_mode`, `pending_filter_mode` (optional), `current_color`, `is_transforming`, `tracking_status`, `point_count`, `can_undo`, `camera_available`, optional diagnostic text. State reflects actual core status, not optimistic UI toggles. If requested mode is unavailable, state remains at actual mode and explains rejection. The UI may read hand/fingertip display coordinates for hover; it may report `pointer_captured` for the current frame to prevent drawing on widgets. The UI must not use a screenshot or pixels to infer authoritative XYZ, transform, undo or filter state.

Core consumes commands once per frame in deterministic order (quit, mode switch, Undo before new gesture edits; then remaining configuration/actions as applicable). Avoid duplicate activations from sustained hover; new controls must re-arm on leave or deliberate new selection. Filter changes are not history commands. When active, UI distinguishes current and pending filter. UI drawing controls use the existing pointing convention, not a new gesture classifier. If a widget consumes a pointing sample, do not add a point under it (proposed shared integration default). No direct deletion of occluded points.

## 5. Frame contracts and coordinate invariants

| Data | Format | Owner |
|---|---|---|
| Camera color | H×W×3 RGB uint8 at contract; original OpenCV BGR converted explicitly | integration |
| Depth | H×W float32 mm, aligned with RGB; None in 2D; invalid consistently masked | integration |
| Landmarks | 21×2 px / 21×3 mm; per-hand and per-landmark validity | application |
| Point cloud | N×2 or N×3 float64; N×3 RGB uint8; N stable IDs; no stored radius | data |
| Drawing overlay | H×W×4 straight-alpha RGBA, zero alpha where occluded | core presentation |
| UI overlay | H×W×4 straight-alpha RGBA, same canvas | UI presentation |
| Final frame | camera + drawing + depth indicator + UI, one mirror, BGR at OpenCV boundary | compositor |

Geometry uses unmirrored camera-space (X right, Y down, Z forward). The existing mirror is applied once to the complete geometric composition; do not mirror depth or points independently. If UI designed in display-space, map hit tests with `u_raw = W-1-u_display` and composite its overlay with one corresponding conversion; text must read normally. Never infer units or change coordinate conventions locally. UI can change layout but must not change camera calibration or dimensions of shared layers. Depth gauge represents current fingertip depth and drawing depths, not a color map; it is calculated by core, UI may style the read-only information with agreed adapter.

## 6. Integration review gates

Before a UI merge run legacy webcam behavior, no-hands rendering, open-palm start/rotate/translate/commit/loss, no scale, Undo stroke/transform/delete, independent 2D/3D drawings, both filters plus pending switch, mirrored asymmetric overlay and occlusion, repeated hover activation, missing camera and invalid depth. Use synthetic RGB-D fixtures if Gemini unavailable. Verify read-only state and that UI never imports/modifies stores or private transforms. Review Git diff for unauthorized changes and comments. Run both branches' tests after merge; report actual results PASS/FAIL/NOT RUN. 60 FPS, 100 ms active latency, 1° stationary jitter, 10,000 points remain targets, not verified claims.

## 7. Copyable instruction for UI coding agents

> Read this document and revision 2 SPECIFICATION.md before editing. Inspect the actual repository and preserve all existing code except minimal necessary integration hooks, each with a detailed English explanation. Put new UI functionality in the presentation/ui cluster. Use the shared command/read-only state contract. Do not implement or replace camera capture, legacy recognition, transformation, filtering, drawing store, action history, depth or occlusion. Do not create a second main loop or apply a second mirror. If the public core contract is not yet available, build/test the UI against a mock implementing that exact contract, not a parallel production implementation. Coordinate any contract change. Report all touched files and regression tests; never claim hardware testing you did not perform.

## 8. Unverified / integration assumptions

The supplied sources do not contain the new core or UI extensions, so current implementation status, Gemini model/SDK, and performance remain unverified. Two open palms for both movement and rotation, deferred active-filter switching, and pointer capture over UI are design choices to keep behavior deterministic. They should be checked with the project owner. No source file was modified to produce this document.
