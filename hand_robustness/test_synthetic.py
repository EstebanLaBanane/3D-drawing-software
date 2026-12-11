"""No webcam needed: tests filters + gestures with synthetic hands.  Run: python test_synthetic.py"""
import numpy as np
from filters import OneEuroFilter
from gestures import GestureClassifier, Debouncer, Gesture
from strokes import StrokeBuilder

rng = np.random.default_rng(0)
from synth import make_hand, rot, _X


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return cond


ok = True
# ---- 1. classifier on clean poses -------------------------------------
cases = {
    "POINT": make_hand({"index"}), "PEACE": make_hand({"index", "middle"}),
    "OPEN": make_hand(set(_X), thumb=True), "FIST": make_hand(set()),
    "PINCH": make_hand({"index"}, pinch=True),
}
for name, lm in cases.items():
    ok &= check(f"classify {name}", GestureClassifier().update(lm) == Gesture[name])
ok &= check("POINT ignores thumb", GestureClassifier().update(make_hand({"index"}, thumb=True)) == Gesture.POINT)

# ---- 2. rotation + scale invariance ------------------------------------
inv = all(GestureClassifier().update(rot(lm, s) * (50 + 30 * s)) == Gesture[n]
          for n, lm in cases.items() for s in range(5))
ok &= check("rotation/scale invariant (5 random 3D rotations x all gestures)", inv)

# ---- 3. One Euro: static hand, 2px noise @30fps -------------------------
base = make_hand({"index"}) * 200 + 300
f = OneEuroFilter()
raw, sm = [], []
for i in range(300):
    n = base + rng.normal(0, 2.0, base.shape)
    raw.append(n); sm.append(f(n, i / 30))
rj = np.std(np.array(raw[60:]) - base); sj = np.std(np.array(sm[60:]) - base)
print(f"     static jitter: raw {rj:.2f}px -> filtered {sj:.2f}px ({rj/sj:.1f}x steadier)")
ok &= check("filter cuts static jitter by >2.5x", rj / sj > 2.5)

# ---- 4. One Euro: fast motion keeps low lag -------------------------------
f = OneEuroFilter()
lag = []
for i in range(300):
    x = 300 + 150 * np.sin(2 * np.pi * 0.7 * i / 30)    # 0.7 Hz sweep, ~660 px/s peak
    pos = np.array([[x, 200.0, 0.0]])
    out = f(pos + rng.normal(0, 2.0, pos.shape), i / 30)
    lag.append(abs(out[0, 0] - x))
print(f"     moving: mean tracking error {np.mean(lag[60:]):.1f}px, max {np.max(lag[60:]):.1f}px")
ok &= check("moving tracking error < 25px", np.mean(lag[60:]) < 25)

# ---- 5. hysteresis: finger oscillating around the threshold ------------------
clf, flips, prev = GestureClassifier(), 0, None
for i in range(200):
    lm = make_hand({"index"}).copy()
    # nudge index tip so the PIP angle wobbles around ~150 deg (between thresholds)
    lm[8] = lm[7] + (lm[8] - lm[7]) + rng.normal(0, 0.012, 3)
    g = clf.update(lm)
    flips += (prev is not None and g != prev); prev = g
ok &= check(f"hysteresis: stable under wobble ({flips} flips in 200 frames)", flips <= 2)

# ---- 6. debouncer ----------------------------------------------------------------
deb = Debouncer(confirm_frames=4, initial=Gesture.POINT)
seq = [Gesture.POINT] * 5 + [Gesture.FIST] + [Gesture.POINT] * 3 + [Gesture.UNKNOWN] * 2 + [Gesture.POINT] * 3
out = [deb.update(g) for g in seq]
ok &= check("debouncer ignores 1-frame glitch + UNKNOWN gaps", all(o == Gesture.POINT for o in out))
deb = Debouncer(4, Gesture.POINT)
out = [deb.update(Gesture.FIST) for _ in range(6)]
ok &= check("debouncer switches after 4 consistent frames", out[2] == Gesture.POINT and out[3] == Gesture.FIST)

# ---- 7. strokes ----------------------------------------------------------------------
sb = StrokeBuilder(min_step=3)
for p in [(0, 0), (1, 0), (2, 1), (10, 0), (20, 5)]:
    sb.add(p)
sb.end_stroke(); sb.add((50, 50)); sb.add((60, 60))
ok &= check("stroke: min_step drops jitter, pen-up starts new stroke",
            len(sb.strokes) == 2 and len(sb.strokes[0]) == 3)

print("\nALL PASSED" if ok else "\nSOME FAILED")
raise SystemExit(0 if ok else 1)
