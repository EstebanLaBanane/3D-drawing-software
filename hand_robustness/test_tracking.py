"""Tests the tracking logic in HandTracker.update() with fake detections (no MediaPipe, no camera)."""
import numpy as np
from tracker import HandTracker
from gestures import Gesture
from synth import make_hand

W = 640
rng = np.random.default_rng(1)


def new_tracker(**kw):
    tr = object.__new__(HandTracker)        # skip __init__ -> no mediapipe needed
    tr.hold_frames = kw.get("hold_frames", 6)
    tr.match_radius = 0.25
    tr._fkw = dict(min_cutoff=0.7, beta=0.02)
    tr._confirm = 4
    tr._tracks, tr._next_id = {}, 0
    return tr


def det(offset, label, ext=("index",), noise=2.0):
    pts = make_hand(set(ext)) * 150 + np.array([offset[0], offset[1], 0.0])
    return (pts + rng.normal(0, noise, pts.shape), label, 0.9)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name); return cond

ok = True

# 1. handedness flicker on one hand -> stable id + voted label
tr = new_tracker(); ids, labels = set(), []
for i in range(60):
    lab = "Left" if i % 5 == 0 else "Right"          # 20% wrong labels
    hs = tr.update([det((300, 400), lab)], W, i / 30)
    ids.add(hs[0].id); labels.append(hs[0].label)
ok &= check("one hand keeps ONE id despite flickering handedness", len(ids) == 1)
ok &= check("voted label is stable 'Right' after warm-up", set(labels[20:]) == {"Right"})

# 2. gesture comes out debounced POINT from noisy input
ok &= check("noisy POINT pose is published as POINT", hs[0].gesture == Gesture.POINT)

# 3. dropout hold
tr = new_tracker(hold_frames=6)
for i in range(20): tr.update([det((300, 400), "Right")], W, i / 30)
held = [tr.update([], W, (20 + k) / 30) for k in range(6)]
ok &= check("hand kept for 6 dropped frames, flagged held",
            all(len(h) == 1 and h[0].held for h in held))
gone = tr.update([], W, 26 / 30)
ok &= check("hand removed after hold_frames exceeded", gone == [])
back = tr.update([det((300, 400), "Right")], W, 27 / 30)
ok &= check("reappearing hand gets a fresh track", len(back) == 1 and not back[0].held)

# 4. dropout recovery within hold window keeps same id + smoothing state
tr = new_tracker()
for i in range(20): h0 = tr.update([det((300, 400), "Right")], W, i / 30)
for k in range(3): tr.update([], W, (20 + k) / 30)
h1 = tr.update([det((302, 401), "Right")], W, 23 / 30)
ok &= check("short dropout: same id on return", h1[0].id == h0[0].id)

# 5. two hands, order of detections swapped each frame -> ids don't swap
tr = new_tracker(); swaps = 0; prev = None
for i in range(40):
    a, b = det((150, 400), "Left"), det((480, 400), "Right")
    hs = tr.update([a, b] if i % 2 else [b, a], W, i / 30)
    cur = {h.label: h.id for h in hs}
    if prev and cur != prev: swaps += 1
    prev = cur
ok &= check("two hands keep their ids when detection order flips", swaps == 0 and len(hs) == 2)

# 6. smoothing actually applied: smoothed skeleton steadier than raw
tr = new_tracker(); raw, sm = [], []
for i in range(120):
    hs = tr.update([det((300, 400), "Right")], W, i / 30)
    raw.append(hs[0].raw_landmarks.copy()); sm.append(hs[0].landmarks.copy())
rj, sj = np.std(np.diff(raw[30:], axis=0)), np.std(np.diff(sm[30:], axis=0))
print(f"     frame-to-frame skeleton wobble: raw {rj:.2f}px -> smoothed {sj:.2f}px")
ok &= check("smoothed skeleton wobbles less than raw", sj < 0.6 * rj)

print("\nALL PASSED" if ok else "\nSOME FAILED"); raise SystemExit(0 if ok else 1)
