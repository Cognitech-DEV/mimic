# Phase-2 pair 1 academic (task C): full CREMA-D training — 2026-12-24

Question: does training on the full CREMA-D pool (license-clean,
ODbL/DbCL; Cao et al. 2014) reach the phase-2 clean target
val >= 75, and how do the blendshape and GNM paths compare at
this data scale?

Setup (protocol identical to pair 4, `harness/pair4_eval.py`):
train actors 1001-1080 (6,540 clips), validation actors
1081-1091 (902 clips) frozen, zero tuning, fusion w=0.5 frozen.
Dev = 5-fold actor-grouped CV inside the train pool (16 actors /
~1,310 clips per fold) — dev definition changed again (pair 4 dev
was RAVDESS LOAO); dev numbers are not comparable across pairs,
val actors also differ per pair. Features: mean+peak, per-actor
neutral calibration (leave-one-out on neutral clips; enrollment
assumption), GNM actor_scale, audio A2 per-speaker neutral
normalization + logreg (C=0.5). Main config: HistGradientBoosting
(150 iter, lr 0.08, 15 leaves, top-200 variance features).
Cells: XGBoost / LightGBM, fixed untuned hyperparameters
(300 trees, lr 0.05, depth 4 / 15 leaves), identical features.
6 labels — CREMA-D has no SURPRISE (verified in meta.json).
One train clip (`1076_MTI_SAD_XX`) has no MediaPipe face:
dropped from the blendshape path only (6,539 train clips);
GNM/audio keep it. Script: `harness/phase2_pair1_eval.py`,
run on pop-os (`nice -n 10`, CI runners idle).

## Three numbers (face / audio / fused, %)

Audio (shared): dev 56.4 / val 51.1.

| path + model | face dev | face val | fused dev | fused val | gap |
|---|---|---|---|---|---|
| GNM HGB (main) | 68.7 | 67.4 | 78.3 | **76.1** | -2.2pt |
| GNM XGBoost | 69.4 | 68.4 | 79.4 | 75.4 | -4.0pt |
| GNM LightGBM | 69.5 | 68.9 | 78.5 | **76.4** | -2.1pt |
| blendshape HGB (main) | 70.2 | 68.3 | 78.0 | 74.3 | -3.7pt |
| blendshape XGBoost | 69.8 | 68.6 | 78.1 | 74.7 | -3.4pt |
| blendshape LightGBM | 69.9 | 68.3 | 78.1 | 75.5 | -2.6pt |

## Verdicts

- **Clean target val >= 75: MET on the GNM path** (all three
  models, main config 76.1) and by blendshape+LightGBM (75.5);
  blendshape main config 74.3 misses narrowly. All training data
  is CREMA-D only — no RAVDESS weights involved, so this number
  is shippable in principle (classifier export still owed).
- Dual number (dev >= 80 AND gap <= 15pt): gap half passes
  easily (-2.1..-4.0pt, in-domain val now); dev half still
  fails (best 79.4 XGBoost GNM fused). Note dev is now
  same-corpus actor CV, a harder and more honest dev than
  pair-4's mixed definition.
- vs history: research-best val fused 69.1 (pair 4, multi-corpus
  incl. RAVDESS, val actors 1016-1020) -> 76.1 (+7.0pt) with
  ~5.4x in-domain training clips. Shipped clean face-only 60.0
  (actors 1021-1025) -> face-only val now 67.4 GNM / 68.3
  blendshape on fresh actors. Data scale was the lever, as
  phase-2 plan bet.
- Model cells: LightGBM >= HGB >= XGBoost on val for both paths;
  XGBoost has the best dev but worst val (mild overfit to train
  actors). Differences are ~1pt = ~9 clips; 6 cells on one val
  set is multiple comparisons — adoption of LightGBM over HGB
  should be confirmed on the next fresh actor round or by dev
  (dev also favours LightGBM on GNM face, ties on blendshape).
- Paths converge at scale: face val 67.4-68.9 across both paths
  and all models. Blendshape face is as good as GNM face;
  GNM's fused edge (+1.8pt main config) comes from complementarity
  with audio, not face accuracy alone.

## Per-class recall, validation fused (main config)

| class | GNM | blendshape | audio |
|---|---|---|---|
| ANGRY | 72.7 | 76.0 | 65.6 |
| DISGUST | 82.5 | 84.4 | 46.8 |
| FEAR | **49.4** | **51.3** | **29.2** |
| HAPPY | 79.2 | 74.0 | 40.3 |
| NEUTRAL | 86.4 | 77.3 | 53.8 |
| SAD | 87.7 | 83.1 | 71.4 |

FEAR remains the binding class on every modality (face-only
48.7 GNM / 53.9 blendshape; audio 29.2 drags fusion). Next
lever candidates, cheapest first: (1) audio features/model
(audio val 51.1 is now the weakest modality; FEAR/HAPPY audio
recall <41% — eGeMAPS-style set or small learned embedding);
(2) FEAR-focused face features (eye/brow dynamics beyond
mean+peak); (3) temporal features (dynamics were selection-noise
at small n; retry at 6.5k clips); (4) fusion weight/class-prior
calibration tuned on dev CV only. Validation actors 1081-1091
are now consumed for reporting; further tuning must use dev CV.

Files: `results.csv`, `results.json` (incl. per-class counts),
`experiment_evolution_phase2_pair1.png` (also copied to
`results/experiment-matrix/`, whose `experiment_evolution.png`
now shows the cumulative dev/val series).
