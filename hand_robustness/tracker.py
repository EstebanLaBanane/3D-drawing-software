"""MediaPipe wrapper that returns STABLE hands.

What it adds on top of raw `mp.solutions.hands`:
  - One Euro smoothing of all 21 landmarks (static skeleton when hand is still)
  - Dropout hold: if MediaPipe loses the hand for a few frames, keep showing
    the last pose instead of the pen suddenly lifting / skeleton vanishing
  - Hand identity: detections are matched to tracks by wrist position, and the
    Left/Right label is a majority vote over recent frames. Raw MediaPipe
    handedness flickers between Left/Right on a single hand, which would
    otherwise break "only the right hand draws" and reset the filters.
  - Debounced gestures (see gestures.py)

Coordinates in HandState.landmarks are PIXELS (x, y) with z scaled like x.
"""
from collections import deque, Counter
from dataclasses import dataclass, field
import time
import numpy as np

if __package__:
    from .filters import OneEuroFilter
    from .gestures import GestureClassifier, Debouncer, Gesture
else:
    from filters import OneEuroFilter
    from gestures import GestureClassifier, Debouncer, Gesture


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def _ensure_model():
    """Newer MediaPipe needs hand_landmarker.task. Download it once next to this file."""
    import os, urllib.request
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
    if not os.path.exists(path):
        print("Downloading hand_landmarker.task (~8 MB, one time)...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


@dataclass
class HandState:
    id: int
    label: str                 # "Left" / "Right" (voted, as seen by the USER)
    landmarks: np.ndarray      # (21, 3) smoothed, pixels
    raw_landmarks: np.ndarray  # (21, 3) unsmoothed, pixels (for debugging)
    gesture: Gesture           # debounced
    raw_gesture: Gesture       # per-frame, noisy
    held: bool                 # True if this frame is a dropout fill-in
    missed: int                # consecutive frames not detected
    world: np.ndarray = None   # (21, 3) hand shape in metres, hand-centred; None if unavailable

    @property
    def index_tip(self):
        """(x, y) pixel position of the smoothed index fingertip."""
        return float(self.landmarks[8, 0]), float(self.landmarks[8, 1])


@dataclass
class _Track:
    id: int
    filt: OneEuroFilter
    clf: GestureClassifier = field(default_factory=GestureClassifier)
    deb: Debouncer = field(default_factory=Debouncer)
    votes: deque = field(default_factory=lambda: deque(maxlen=15))
    last_raw: np.ndarray = None
    last_smooth: np.ndarray = None
    last_world: np.ndarray = None
    last_raw_gesture: Gesture = Gesture.UNKNOWN
    missed: int = 0


class HandTracker:
    def __init__(self,
                 mirrored_input=True,      # True if you cv2.flip(frame, 1) BEFORE process()
                 max_hands=2,
                 hold_frames=6,            # frames to keep a lost hand alive
                 match_radius=0.25,        # x frame width: max wrist jump to be "same hand"
                 min_cutoff=0.7, beta=0.02,
                 confirm_frames=4,
                 detection_conf=0.6, tracking_conf=0.5,
                 model_complexity=1,
                 backend="auto",           # "auto" | "legacy" | "tasks"
                 model_path=None):         # hand_landmarker.task, only for "tasks"
        import mediapipe as mp  # imported lazily so filters/gestures stay testable
        self._mp = mp
        self.max_hands, self.detection_conf, self.tracking_conf = max_hands, detection_conf, tracking_conf
        if backend == "auto":
            backend = "legacy" if hasattr(mp, "solutions") else "tasks"
        self.backend = backend
        if backend == "legacy":      # mediapipe <= ~0.10.2x : mp.solutions.hands
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=max_hands,
                model_complexity=model_complexity,
                min_detection_confidence=detection_conf,
                min_tracking_confidence=tracking_conf)
        else:                        # newer mediapipe: Tasks API needs a model file
            model_path = model_path or _ensure_model()
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO, num_hands=max_hands,
                min_hand_detection_confidence=detection_conf,
                min_hand_presence_confidence=tracking_conf,
                min_tracking_confidence=tracking_conf)
            self.hands = vision.HandLandmarker.create_from_options(opts)
        self._last_ts_ms = -1
        self.mirrored_input = mirrored_input
        self.hold_frames = hold_frames
        self.match_radius = match_radius
        self._fkw = dict(min_cutoff=min_cutoff, beta=beta)
        self._confirm = confirm_frames
        self._tracks = {}
        self._next_id = 0

    # ------------------------------------------------------------------
    def process(self, bgr_frame, t=None):
        """Returns a list[HandState]. Pass a monotonic timestamp `t` in
        seconds if you have one; otherwise time.monotonic() is used."""
        t = time.monotonic() if t is None else t
        h, w = bgr_frame.shape[:2]
        return self.update(self._detect(bgr_frame, t, w, h), w, t)

    def _detect(self, bgr_frame, t, w, h):
        """Backend-specific part. Returns [(pts (21,3) px, label, score, world (21,3) m)]."""
        import cv2
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        raw = []   # (list of (x,y,z) normalised, label, score, list of (x,y,z) metres)
        if self.backend == "legacy":
            res = self.hands.process(rgb)
            for lms, hd, wd in zip(res.multi_hand_landmarks or [], res.multi_handedness or [],
                                   res.multi_hand_world_landmarks or []):
                c = hd.classification[0]
                raw.append(([(p.x, p.y, p.z) for p in lms.landmark], c.label, c.score,
                            [(p.x, p.y, p.z) for p in wd.landmark]))
        else:
            ts = max(int(t * 1000), self._last_ts_ms + 1)   # must strictly increase
            self._last_ts_ms = ts
            res = self.hands.detect_for_video(
                self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
            for lms, cats, wd in zip(res.hand_landmarks, res.handedness, res.hand_world_landmarks):
                raw.append(([(p.x, p.y, p.z) for p in lms], cats[0].category_name, cats[0].score,
                            [(p.x, p.y, p.z) for p in wd]))
        dets = []
        for pts, label, score, world in raw:
            pts = np.array(pts) * np.array([w, h, w])
            if not self.mirrored_input:  # MediaPipe assumes a mirrored image
                label = "Left" if label == "Right" else "Right"
            dets.append((pts, label, score, np.array(world, dtype=float)))
        return dets

    def update(self, dets, w, t):
        """Pure tracking logic (no MediaPipe): identity matching, label voting,
        smoothing, gestures, dropout hold. Unit-tested in test_tracking.py."""
        if not np.isfinite(t) or not np.isfinite(w) or w <= 0:
            raise ValueError("Tracking requires finite time and a positive frame width")
        # The hand shape in metres is optional: detections may be (pts, label, score).
        dets = [(np.asarray(p, dtype=float), label, rest[0] if rest else None)
                for p, label, _, *rest in dets
                if np.shape(p) == (21, 3) and np.isfinite(p).all()
                and label in ("Left", "Right")]
        # --- match detections to existing tracks by wrist distance --------
        pairs = []
        for di, (pts, _, _) in enumerate(dets):
            for tid, tr in self._tracks.items():
                if tr.last_raw is None:
                    continue
                d = np.linalg.norm(pts[0, :2] - tr.last_raw[0, :2])
                if d < self.match_radius * w:
                    pairs.append((d, di, tid))
        pairs.sort()
        used_d, used_t = set(), set()
        for d, di, tid in pairs:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di); used_t.add(tid)
            self._update_track(self._tracks[tid], *dets[di][:2], t, dets[di][2])
        for di, (pts, label, world) in enumerate(dets):
            if di not in used_d:  # new hand
                tr = _Track(self._next_id, OneEuroFilter(**self._fkw),
                            deb=Debouncer(self._confirm))
                self._next_id += 1
                self._tracks[tr.id] = tr
                self._update_track(tr, pts, label, t, world)
                used_t.add(tr.id)

        # --- age out tracks that weren't seen ------------------------------
        out = []
        for tid in list(self._tracks):
            tr = self._tracks[tid]
            if tid not in used_t:
                tr.missed += 1
                if tr.missed > self.hold_frames:
                    del self._tracks[tid]
                    continue
            out.append(self._snapshot(tr))
        return sorted(out, key=lambda s: s.id)

    def get(self, hands, label):
        """First hand with the given voted label ('Right'/'Left'), or None."""
        return next((h for h in hands if h.label == label), None)

    def reset_tracking(self):
        """Discard pixel-space state after capture geometry changes."""
        self._tracks.clear()

    def close(self):
        self.hands.close()

    # ------------------------------------------------------------------
    def _update_track(self, tr, pts, label, t, world=None):
        tr.missed = 0
        tr.last_world = world
        tr.last_raw = pts
        tr.votes.append(label)
        tr.last_smooth = tr.filt(pts, t)
        tr.last_raw_gesture = tr.clf.update(tr.last_smooth)  # classify SMOOTHED pose
        tr.deb.update(tr.last_raw_gesture)

    def _snapshot(self, tr):
        label = Counter(tr.votes).most_common(1)[0][0]
        return HandState(tr.id, label, tr.last_smooth, tr.last_raw,
                         tr.deb.current, tr.last_raw_gesture,
                         held=tr.missed > 0, missed=tr.missed, world=tr.last_world)
