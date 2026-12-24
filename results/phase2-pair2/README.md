# Phase-2 pair 2 academic: rich audio + FEAR dynamics — 2026-12-24

Question: pair 1 left audio as the weakest modality (dev 56.4 /
val 51.1) and FEAR as the binding class (fused recall ~50% on val).
Do (1) richer audio features/models and (2) face temporal-dynamics
features move face/audio/fused and FEAR recall at 6.5k-clip scale?

## Protocol (changed — no fresh actors exist)

CREMA-D has 91 actors (1001–1091); pair 1 consumed all of them
(train 1001–1080 = 6,540 clips, val 1081–1091 = 902 clips). There is
no un-consumed actor segment. **Primary metric: dev = the same
5-fold actor-grouped CV inside the train pool as pair 1** (GroupKFold,
16 actors/fold); all cell selection and tuning in this pair used dev
OOF only. Actors 1081–1091 are reported as **val\*** — a consumed
secondary check (models trained on the full train pool), explicitly
**not** a zero-tuning validation. Fusion w=0.5 frozen for headline
numbers; dev-OOF w sweep and FEAR log-bias sweep below. Training data
CREMA-D only (ODbL/DbCL); no RAVDESS weights. Calibration /
actor_scale / audio A2 per-actor neutral enrollment as pair 1.
Scripts: `harness/phase2_pair2_extract.py`,
`harness/phase2_pair2_eval.py`, run on pop-os (`nice -n 10`,
≤6 workers, CI runners idle at start; load rose mid-run from
concurrent work, jobs stayed nice'd).

One protocol delta vs pair 1: feature selection is top-k by one-way
ANOVA F inside each training fold (pair 1: top-200 variance). F is
scale-free across heterogeneous feature blocks. Controls re-run
under F-selection: G0 face dev 70.6 (pair 1 variance-selected: 68.7),
baseline fused dev 80.3 (pair 1: 78.3) — **F-selection alone is worth
≈+2pt fused dev**; all pair-2 deltas below are vs the re-run controls,
not vs pair-1 numbers.

## Audio (weakest modality)

Rich set: 161-dim eGeMAPS-style functionals via librosa (no openSMILE
in the harness venv; inspired by, not the official 88-dim set):
F0/RMS/spectral sequences → mean/std/p10/p90/range/slope/peak-timing/
half-diff, MFCC+Δ functionals, spectral contrast, jitter/shimmer
proxies, pause/onset stats, thirds contour.

| cell | dev | val* | FEAR dev | FEAR val* |
|---|---|---|---|---|
| A0 base33 logreg (control) | 56.4 | 51.1 | 43.7 | 29.2 |
| A1 rich logreg C=0.5 +A2 | 62.9 | 56.7 | 50.7 | 30.5 |
| A8 base+rich logreg +A2 | 63.2 | 57.1 | 51.1 | 31.8 |
| A4 rich logreg, no A2 | 57.5 | 43.4 | 47.3 | 16.2 |
| A6 rich HGB | 64.1 | 57.4 | 47.7 | 35.1 |
| **A7 rich LightGBM** | **64.4** | **58.5** | 48.8 | 35.7 |

Rich features: +6.5pt dev (logreg) to +8.0pt (LightGBM). A2 neutral
normalization is essential (+5.4pt dev, +13pt val*); C sweep flat
(62.8–63.0); class_weight=balanced no accuracy gain. Audio FEAR
recall stays ≤51% dev / ≤36% val* — improved, still weakest.

emotion2vec: **not run**. emotion2vec+ base is ~90M params under the
FunASR Model License (not Apache-2.0; HF card `license: other`),
~119 MB even as third-party int8 ONNX vs the current 0.8 MB shipped
asset, and needs torch/FunASR (not in harness venv). License-clean
shipping is unresolved, so it stays a deferred research A/B, never
in shipped weights without a license decision.

## Face dynamics (FEAR)

GNM sequence blocks appended to mean+|peak| (766): std, mean|vel|,
mean|acc| (MA3-smoothed), phase (thirds diffs + per-dim peak
timing), scalars. HGB main config, F-selected top-200 unless noted.

| cell | dev | val* | FEAR dev | FEAR val* |
|---|---|---|---|---|
| G0 base (control) | 70.6 | 69.1 | 60.6 | 53.9 |
| G1 +std | 71.7 | 71.1 | 61.8 | 51.3 |
| G2 +std+vel+acc | 72.7 | 72.2 | 62.4 | 55.8 |
| G3 +phase+peaktime | 73.2 | 71.3 | **65.6** | 53.9 |
| **G4 all dynamics, top-400** | **74.5** | **73.8** | 65.1 | 53.9 |
| G4 all dynamics, top-200 | 73.3 | 72.7 | 65.8 | 54.5 |
| G0 base, top-400 | 70.7 | 70.0 | 59.1 | 54.5 |
| G5 dynamics only | 58.1 | 60.4 | 38.4 | 30.5 |
| B0 blendshape (control) | 69.9 | 68.3 | 60.3 | 53.9 |
| B1 blendshape +std/pose/gaze | 71.3 | 68.4 | 63.1 | 52.6 |

Dynamics work at this scale (they were selection noise at small n):
+3.8pt dev / +4.8pt val* for G4-400 vs G0. The top-400 budget alone
is not the cause (G0-400: +0.1pt); dynamics need the larger budget
(G4-200: 73.3). Phase features are the FEAR lever on dev
(60.6 → 65.6) but FEAR val* barely moves (53.9 → 53.9–55.8 across
cells) — the 11 val* actors' FEAR is harder than the train pool's;
dev FEAR gains should not be quoted as expected field gains.
Dynamics alone are weak (58.1) — complement, not replacement.
class_weight=balanced: no gain (72.5 vs 72.7). LightGBM ≈ HGB.

## Three numbers (face / audio / fused, w=0.5 frozen, %)

| config | face dev | audio dev | fused dev | face val* | audio val* | fused val* | FEAR fused dev/val* |
|---|---|---|---|---|---|---|---|
| baseline G0+A0 | 70.6 | 56.4 | 80.3 | 69.1 | 51.1 | 78.5 | 67.9 / 53.9 |
| new audio only G0+A7 | 70.6 | 64.4 | 83.2 | 69.1 | 58.5 | 79.7 | 71.3 / 54.5 |
| new face only G4+A0 | 74.5 | 56.4 | 81.2 | 73.8 | 51.1 | 79.2 | 69.4 / 53.2 |
| **both_new G4+A7** | **74.5** | **64.4** | **83.6** | **73.8** | **58.5** | **80.6** | **71.8 / 54.5** |
| both_new, logreg audio G4+A8 | 74.5 | 63.2 | 83.3 | 73.8 | 57.1 | 78.9 | 73.5 / 50.0 |
| blendshape B1+A7 | 71.3 | 64.4 | 82.3 | 68.4 | 58.5 | 78.2 | 71.0 / 51.3 |

Dev-OOF sweeps (both_new): w optimum 0.45 (83.8 vs 83.6 at w=0.5 —
marginal, keep 0.5); FEAR log-bias +0.2 → dev 83.7, FEAR dev recall
71.8 → 75.8 (bias is a dev-tuned knob; val* FEAR response untested
by design — do not ship without a fresh-actor check).

Per-class fused recall, both_new: dev ANGRY 88.2 / DISGUST 84.1 /
FEAR 71.8 / HAPPY 91.9 / NEUTRAL 91.3 / SAD 75.2; val* 79.9 / 82.5 /
54.5 / 86.4 / 92.4 / 89.6. FEAR remains binding; SAD is the
second-weakest on dev but strong on val* (actor-pool heterogeneity).

## Verdicts / adoption recommendation

- Dev fused 80.3 → 83.6 (+3.2pt: audio +2.8, face dynamics +0.8
  marginal on top of new audio; face alone +0.8 over baseline fused,
  audio alone +2.8). Dev ≥80 is now met on OOF, but selection used
  the same dev (22 cells — winner's curse) and val* is consumed:
  **this is not a clean ≥80 claim.** A fresh-actor corpus (or new
  CREMA-D-style collection) is required to certify; none exists in
  the current pool.
- Adopt for the engineering pair: F-selection (free, +2pt), rich
  audio features, G4 dynamics. Open engineering costs: rich audio
  functionals and dynamics blocks must be reproduced from streaming
  windows in-app (live parity unmeasured — pair-1 live audio already
  approximates harness features); LightGBM audio (A7) needs a Kotlin
  tree-traversal export like HGB's, vs A8 logreg at −0.3pt fused dev
  but better FEAR dev and trivial export. Recommend engineering pair
  A/B A7 vs A8 on live-parity features before choosing.
- FEAR: dev recall 67.9 → 71.8 fused (75.8 with dev-tuned bias);
  val* 53.9 → 54.5. Real but modest; FEAR-specific data (more
  fearful actors/intensities) is the remaining lever, not more
  functionals on the same pool.

Files: `results.csv`, `results.json` (all cells, per-class counts,
sweeps), `experiment_evolution_phase2_pair2.png` (also in
`results/experiment-matrix/`).
