# Mimic GB cal fusion — 2026-12-23

Protocol: RAVDESS 8 actors / 480 clips, LOAO, GNM expression features
(mean+|peak|, 3 frames/clip, 766d), per-actor neutral-mean calibration
on first 383 dims, top-200 variance selection, HistGradientBoosting
(max_iter=150, learning_rate=0.08, max_leaf_nodes=15), audio LOAO probs,
log-linear late fusion. Audio-only: 51.9%.

## As-run result (background job finished 2026-12-23 ~07:18 JST)
- Face-only 65.6%; fusion w0.4 75.8%, **w0.5 76.9%**, w0.6 73.8%, w0.7 71.7%.
- Caveats in that run: feature selection used variance over all actors
  (including held-out), and a NEUTRAL test clip was included in its own
  calibration mean.

## Corrected rerun (in-fold selection, leave-self-out neutral mean)
- Face-only **64.4%**; fusion **w0.4 75.4%**, w0.5 75.0%, w0.6 72.5%, w0.7 70.2%.
- Per-class recall at w0.5: ANGRY 46/64, DISGUST 57/64, FEAR 36/64,
  HAPPY 56/64, NEUTRAL 84/96, SAD 38/64, SURPRISE 43/64.
- Cost (host): predict ~0.7-1.3 ms/clip, model ~1.63 MB (one fold, pickle).
  vs logreg raw200: 0.028 ms/clip, 17 KB, no calibration.

## Verdict
Corrected 75.4% is the new development-set best (prev 74.0% logreg
raw200 fusion), gap to 80% is 4.6 pt, not 3.1 pt as the as-run 76.9%
suggested. The +1.4 pt costs ~96x model size and requires per-person
neutral enrollment; predict cost is still negligible next to GLR
extraction (~200 ms/frame host). Weak classes remain FEAR/SAD/SURPRISE.

Not yet done: CREMA-D held-out validation of this frozen configuration
(needs GLR expression extraction on CREMA-D; current cross-corpus path
is blendshape-based), so 75.4% is a development number only, per the
RAVDESS-develop / CREMA-D-validate rule. Next queued cells unchanged:
T2 full-window temporal features, solver v2, L2 features.
