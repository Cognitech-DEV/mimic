# Mimic M2 classifier experiment group — 2026-12-23

Protocol: RAVDESS 8 actors / 480 clips, LOAO, GNM expression features
(mean+|peak|, 3 frames/clip), audio LOAO probs, log-linear late fusion.
Feature selection inside fold (train actors only) unless noted.
Calibration = per-actor neutral-mean subtraction (enrollment analogue).

## Correction to current best
Matrix best 72.5% used calibrated-200d face probs. Recomputed:
- logreg raw 200d: face 61.0%, fusion w0.5 = **74.0%** (predict 0.028 ms/clip host, model 17 KB)
- logreg cal 400d: face 61.0%, fusion w0.5 = **74.0%** (0.197 ms/clip, 32.6 KB)
- logreg cal 200d: face 58.1% (in-fold selection; 59.4% with global selection), fusion 72.9%
Gap to 80% is 6.0 pt, not 7.5 pt. Pareto point: logreg raw200 (same accuracy, cheaper, no calibration needed).

## Gradient boosting (M2)
- gb raw 100d: face 53.1%, fusion max 63.5% (w0.4); predict 6.6 ms/clip, model 2.29 MB
- gb cal 100d / 200d: face 63.5% / 66.7% (earlier explore1, global feature selection; fusion not yet measured)
- Interaction: calibration hurts logreg at 200d but appears essential for GB (+10~14 pt face). GB cal fusion is the open cell; GB training on this host is very slow (gb raw 200d cell did not finish in ~13 min under CPU throttling), so it needs a leaner config or a longer run.

## Per-class (logreg raw200, face only)
ANGRY 37/64, DISGUST 47/64, FEAR 36/64, HAPPY 53/64, NEUTRAL 64/96, SAD 23/64, SURPRISE 33/64.
Weakest: SAD, SURPRISE, FEAR — audio fusion already rescues part; temporal/L2 features remain the queued contributors (T2, L1-L3, S2).

Files: cells.json, m2_results.json, run_m2_lean.py, make_report.py, experiment_evolution_m2.png
Not yet archived to repo (results/experiment-matrix) — pending Kiji go-ahead in chat.
