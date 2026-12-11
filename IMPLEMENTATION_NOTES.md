# Implementation notes

## Current update: hand_robustness integration

The user explicitly authorized changes throughout the codebase to integrate the
new hand_robustness proposal. This section supersedes earlier baseline-preservation,
10-frame classification and pixel-set sampling descriptions below.

- detector.py now uses HandTracker with the existing local model and Tasks VIDEO
  backend. Removed the old outlier deque and ratio-classifier dispatch from the main
  path. Imports no longer initialize a camera/model; initialization is protected by
  cleanup. Hand.py and the independent recognizer prototype remain available.
- Landmark filtering uses the proposal defaults (.7 Hz min cutoff, .02 beta).
  Stateful angle hysteresis and four-frame confirmation run once per tracked hand;
  Coordinator consumes already-confirmed observations without a second debounce.
  The existing EMA/One Euro selection for drawing transformations remains separate.
- The input remains unmirrored camera-space; mirrored_input=False corrects the
  MediaPipe handedness convention. The final image is mirrored once as before.
  Right means the user's anatomical right hand and needs live validation.
- Held tracks (up to six missed frames) are drawn but never hit-test UI, add points,
  erase, or update transformations. An unfinished drawing stroke survives a short
  right-hand dropout; expiry ends it. Loss of either transform hand commits the last
  valid preview immediately, even while the skeleton is held for display.
- POINT maps to drawing; PEACE maps to the existing two-finger eraser; OPEN starts
  two-hand transforms; FIST/PINCH/UNKNOWN are non-editing. Thumb does not affect
  POINT. The legacy Thumb Up/L labels are no longer used for dispatch.
- Unlike the proposal's unlimited UNKNOWN hold, eight consecutive UNKNOWN frames
  now clear the confirmed gesture, preventing indefinite edits on uncertain poses.
- DrawingStore retains stable IDs and original stroke membership. 2D samples use a
  minimum 3 px step; Chaikin smoothing affects rendering only. Deleted IDs split
  paths, so erase gaps and separate strokes are not joined. Undo restores exact
  stored samples; full 3D projection/depth rendering remains point-based.
- Package-safe tracker imports support both the application and original standalone
  scripts. Reject nonfinite detections/timestamps and degenerate classifier input.
  A frame-size change clears pixel-space tracking through reset_tracking().
- No new UI controls or text added. Original menu, pointer capture, transform border,
  depth gauge and z/q shortcuts retained. Shared command/state contract retained.

Validation: 14 unittest cases PASS, including six new integration regressions;
all supplied synthetic and tracking checks PASS. Synthetic static jitter 1.99 to
0.70 px; frame-to-frame skeleton wobble 2.78 to 0.42 px; synthetic motion mean error
7.1 px (max 19.6). These measure the supplied fixtures, not a physical camera.
Importing detector succeeds without opening capture; compileall and diff checks
run separately. Webcam/physical Gemini tests NOT RUN. No new dependency required.
Earlier benchmark figures below are historical and do not measure this integration.

Remaining limits: identity matching is nearest-wrist without motion prediction and
can swap on crossing hands; handedness votes take time to settle. Real pose thresholds,
backend camera behavior and full pipeline performance require live validation.
Hardware-specific Gemini adapter and visible 3D eraser remain pending as documented.

## Historical implementation record

## Scope and compatibility
Revision 2 implemented as additive packages; detector.py remains the single capture/detect/display loop. Hand.py, Interactible.py, recognizer.py and model assets are unchanged. Existing untracked specification folder retained. No baseline tests existed as source files; camera-opening modules were not imported during tests.

## Existing-file changes (detector.py)
- Imports and optional main_loop(rgbd_source=None): previously webcam-only; inject aligned RGB-D source without SDK coupling (OM-01/03, ARC-01).
- Shared counter / tuple set replaced by Coordinator: independent per-hand confirmation, stable point IDs, independent stores and action histories (RG-02, AH-01). Existing classifier and 10-frame threshold unchanged.
- Per-hand dispatch replaced by observations followed by one coordinator step: enables two-palm transforms and immediate commit on hand loss (PAL-01, TR-07).
- Menu interaction called once per frame, even without hands; legacy timer/callback/selected semantics retained, captured pointer prevents additions under controls (UI-01).
- Points rendered after updates, then one existing mirror; active transformations retain a green border (SV-09, RG-05, TR-01).
- q retained, z and backend-dependent Ctrl+Z code 26 enqueue Undo (AH-01). Ctrl+Z requires live backend verification.
- try/finally finalizes actions and releases cameras, detector and windows (RG-07). Indentation of the existing loop changes only to guarantee cleanup; original capture/detection/tracking logic preserved.
Each changed block has an English explanation with requirement IDs (translated from Russian at the user's request). Existing XY-distance bug and outlier logic intentionally unchanged; live rotation/tracking regression remains necessary.

## Added modules
contracts.py: immutable command/state/calibration contracts. data/drawing_store.py: stable records, unlimited history, whole strokes, inverse rigid Undo. application/coordinator.py: ordering, separate modes, suppression after Undo, pending filters. application/palm_gesture.py: independent extension detector and debounce. application/transform: wheel basis, session snapshot, EMA and One Euro. integration/rgbd_adapter.py: validated injectable aligned provider and depth reconstruction. presentation/spatial_renderer.py: RGBA, virtual z-buffer, real occlusion, gauge and composition. UI implementation is reserved for teammates; no extension button module is installed. Tests and benchmark are independent of camera modules.

## Run
From repository root:

    python -m pip install -r requirements.txt
    python detector.py
    python -m unittest discover -s tests -v
    python tests/benchmark_extensions.py

New buttons and status text have been removed at the user's request; UI work is reserved for teammates. Mode/filter/color commands remain available through the shared contract for future integration. q exits; z is portable Undo fallback. Legacy yellow/green rectangles still print their names. Pointing draws white; Erase locally removes points in 2D. Two independently confirmed open palms rotate/translate without scale. Loss/release commits once. Active session has green border.

RGB-D integration: implement provider.read() -> (BGR uint8 image, aligned HxW float32 depth_mm, Calibration) or None, and release(). Pass AlignedRgbdSource(provider) to detector.main_loop. The physical Gemini adapter cannot be completed without actual model, SDK, alignment and calibration details; no guessed SDK calls or fabricated depth. Ordinary webcam rejects 3D selection with a visible diagnostic. Synthetic tests exercise metric processing without hardware.

## Defaults and limits
SciPy is a new dependency for proper quaternion SLERP (existing dependencies: NumPy, OpenCV, MediaPipe). EMA tau .04 seconds; One Euro min cutoff and derivative cutoff 1 Hz, translation beta .01 per px/mm, rotation beta .2 per radian. Invalid/nonpositive dt rejected. Open palm requires four fingers with consecutive joint cosine <= -.75 and fingertip/wrist distance >1.15 MCP/wrist distance; no thumb/spread requirement. These thresholds need real-pose calibration. Centers use landmarks 0,5,9,13,17; right-hand normal is anatomically reversed. Degenerate bases rejected; implausible pose-jump threshold is not yet implemented.

Depth uses nearest valid pixel, no stale/zero fallback; no metric MediaPipe Z. Radius k=1800 px mm, clamp 1..40 px; real occlusion tolerance 10 mm; invalid real depth leaves pixels visible. 2D radius/thickness 3 matches baseline. Eraser 20 px, grouped continuous action. 3D gesture erasing is conservatively disabled until visible-point selection is implemented; explicit ID deletion is supported. UI geometry is fixed at webcam resolution; narrow canvases need responsive layout. No disk persistence or redo required.

## Validation and acceptance traceability
PASS below means synthetic automated assertions only, never hardware approval. unittest: 8 tests pass; compileall passes. Tests contain stable requirement IDs. Some IDs have partial synthetic coverage and are deliberately NOT RUN as full acceptance below.

Synthetic PASS: TR-01, TR-04, TR-06, TR-07, TR-10; AH-01, AH-02, AH-03, AH-04, AH-05, AH-06; OM-03 (synthetic only), OM-05; FIL-01, FIL-02; SV-04, SV-05, SV-06, SV-10.
NOT RUN/full coverage pending: TR-02, TR-03, TR-05, TR-08, TR-09; SV-01, SV-02, SV-03, SV-07, SV-08, SV-09; OM-01, OM-02, OM-04, OM-06; RG-01, RG-02, RG-03, RG-04, RG-05, RG-06, RG-07, RG-08; PAL-01, PAL-02, PAL-03, PAL-04; FIL-03; UI-01, UI-02; ARC-01. Partial coverage includes missing hand, mode/undo, invalid depths, mirror, SO(3), filter selection; this does not establish full live behavior.

Benchmark actual results are in tests/benchmark_results.json. Scope is 10,000 points, 840x480, transform+render, 5 warmup and 30 measured frames. This is a short synthetic diagnostic, not the specified 30-second full pipeline acceptance protocol. No measured capture FPS, true motion/display latency, dropped frames or live jitter. All hardware performance targets NOT RUN. The Python per-point renderer is a likely performance bottleneck; optimize before claiming 60 FPS.

Manual checklist (NOT RUN): webcam launch/no camera/q; baseline labels/menus; both open palms at rotated/edge-on poses; one-palm/fists rejection; translation/rotation/no scale; loss/reacquisition/commit; whole stroke and transform Undo including held gesture suppression; repeated mode/filter dwell and pending mode; asymmetric depth/mirror/partial occlusion; physical Gemini alignment/mm calibration; both filters on 10k points with 30s full-pipeline FPS/p95 and external latency; stationary orientation 10s max/RMS jitter. Complete these before production/hardware acceptance.
Synthetic benchmark after batching 3D disk rasterization: 2D EMA 16.67 FPS / One Euro 16.94 FPS; 3D EMA 39.20 FPS / One Euro 39.89 FPS (transform+render only). The 60 FPS target is NOT MET in this diagnostic. 3D footprint generation and nearest-depth selection are vectorized; 2D still uses per-point OpenCV calls. Full pipeline targets remain NOT RUN.

Comment translation: all Russian Python comments translated into English at the user's request; requirement markers retained. Python AST comparison confirms executable code is unchanged.

UI removal: removed extensions/presentation/ui/controls.py and its import, initialization, dwell hit tests and rendering calls in detector.py. The new button area no longer captures pointing samples. Preserved the original menu, core transformation border, depth gauge, command contract and keyboard Undo/quit. Updated README; no replacement UI added.
