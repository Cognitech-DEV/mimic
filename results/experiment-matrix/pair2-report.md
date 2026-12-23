# Pair 2: GNM full-window (academic) + E2 keyframe / E3 solver (engineering) — 2026-12-23

Protocol: RAVDESS 480 clips / 8 actors, LOAO, CALM=NEUTRAL. GLR fp16
center crop, every 2nd frame (~15 fps, mean 55.7 frames/clip,
26,719 frames — same frames as T2 blendshape timeseries), solver
identity fixed at mean, reproj 10.5 px. GB cal (in-fold select 200,
leave-self-out neutral calibration on mean block), audio fusion
sweep. Audio-only 51.9% throughout.

## Academic: GNM full-window temporal
| config | face | fused w0.4 | w0.5 | w0.6 |
|---|---|---|---|---|
| A mean+peak (766d) | 69.0% | 76.7% | **77.5%** | 75.8% |
| B full dynamics (3447d) | 31.9% | 57.5% | 54.6% | 50.6% |
| blendshape A (T2, ref) | 67.9% | **75.4%** | — | — |
| GNM 3-frame (ref) | 64.4% | **75.4%** | 75.0% | 72.5% |

Per-class fused w0.4 (A): ANGRY 49/64, DISGUST 57/64, FEAR 42/64,
HAPPY 58/64, NEUTRAL 87/96, SAD 37/64, SURPRISE 38/64.
B dynamics collapses: variance selection over 3447 dims at n=480
picks noise (slope/IQR blocks); dynamics need structured selection,
not more dims. Negative result archived.

**GNM flips the verdict under same conditions**: full-window A
77.5% fused / 69.0% face beats blendshape 75.4% / 67.9%. Gap to
80% narrows to 2.5 pt. Cost remains ~95 ms/frame effective
(GLR 92 ms 4-thread host + warm solve 3.4 ms) vs 28.5 blendshape.

## Engineering E2: keyframe selection
Blendshape change-rate trigger, GLR only on kept frames, A features:
| keep | face | fused w0.4 | effective ms/frame |
|---|---|---|---|
| 100% | 69.0% | 76.7% | 95.4 |
| 50% | 67.9% | 75.2% | 76.2 (28.5 trigger + 0.5x95.4) |
| 25% | 65.4% | 73.5% | 52.4 |

Keyframe selection trades accuracy roughly linearly; 50% keep
loses 1.5 pt for 20% speed. Not a free win at current GLR cost;
revisit if trigger is cheaper than full blendshape (e.g. frame
diff) or GLR gets GPU speed.

## Engineering E3: solver warm start / reduced basis
Uncontended host timing, 128 frames:
| variant | ms/frame | reproj | coeff diff vs orig |
|---|---|---|---|
| orig ALS iters=4 | 14.1 | 6.62 | — |
| closed-form similarity iters=4 | 12.8 | 6.62 | 0 |
| iters=1 (warm-start equiv) | 3.4 | 6.62 | 0.0000 |
| reduced 200d iters=2 | 2.2 | 6.62 | <0.0001 |
| warm sequential iters=1 | 3.4 | — | — |

ALS converges in 1 iteration for coefficients; warm A accuracy
face 68.8% / fused 77.7% (w0.4/0.5) — no loss, nominally best.
Solver is no longer the bottleneck (3.4 vs GLR 92 ms); earlier
122/44 ms figures were CPU-throttling artifacts. Adopt iters=1
warm + reduced basis in Kotlin port.

## Joint Pareto review (pair 2 closed)
- Best accuracy: GNM full-window warm A 77.7% @ ~95 ms/frame.
- Best cheap: blendshape full-window 75.4% @ 28.5 ms/frame.
- E2 keyframe points are dominated by blendshape path on
  speed-accuracy (75.2% @76 vs 75.4% @28.5) — rejected for now.
- GNM case is now empirical, not hypothetical: +2.3 pt fused at
  3.3x frame cost. Whether that trade is worth it depends on
  on-device GLR fps (GPU delegate), still unmeasured.
- Next pair suggestion: academic = L2 head-pose/gaze features on
  top of GNM A (SAD/SURPRISE weakest) or solver v2 identity;
  engineering = E4 XNNPACK/GPU delegate measurement + E5 fp16
  asset, i.e. attack the 92 ms GLR term, now the dominant cost.
  CREMA-D fused validation still owed before any 80% claim.
