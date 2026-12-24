# Phase-2 main config exported to shipped app — 2026-12-24

The phase-2 pair-1 main config (results/phase2-pair1/: GNM HGB
fused val 76.1, blendshape HGB 74.3, audio logreg 51.1, fusion
w=0.5, per-actor neutral calibration; CREMA-D actors 1001-1080
train, 1081-1091 frozen val) is now the shipped classifier in the
app, replacing the phase-1 CREMA-D-only logreg weights as the
primary path (phase-1 estimators remain as asset-missing fallback).

Export: `harness/export_phase2_models.py` retrains the exact main
config on pop-os and writes `app/src/main/assets/phase2_models.bin`
(801,885 B: two HGB models, 26,100 tree nodes each, audio logreg,
population neutral-calibration defaults, blendshape name order).
Kotlin inference: `emotion/Phase2Models.kt` (pure tree traversal,
no Android deps). License: CREMA-D only (ODbL/DbCL, NOTICE
attribution); no RAVDESS weights shipped.

Consistency verification (report.json): exported traversal vs
sklearn on the 902-clip validation pool — max probability diff
0.0 for both face models; reproduced face val 67.4/68.3, fused
76.1/74.3, audio 51.1. Kotlin unit test Phase2ModelsTest checks
the shipped asset against a synthetic-input fixture (16 samples
per model, harness-generated expected probabilities).

Calibration接入: Calibrate screen enrolls neutral face (per
backend) + voice, stored on-device (calibration.bin, normalization
only); without enrollment, population neutral defaults from the
train pool are used — the reported 76.1 assumes per-actor neutral
enrollment, so unenrolled live accuracy will be lower.

Known live-vs-harness gaps (not export errors): audio features
are approximated from 512-sample streaming frames (autocorrelation
F0 vs librosa YIN, MFCC scaling, rolloff/ZCR estimators) instead
of whole-clip librosa; face window is trailing 3 s vs acted clip.
Live accuracy therefore differs from 76.1 until measured on
device / self-collected data.

## v2 asset (2026-12-24, live-bias fix)

Superseded by the dual-calibration v2 asset: per-modality
enrolled + population models, audio trained on the app streaming
estimator over the live segment protocol. Enrolled fused val
75.1 (GNM) / 73.4 (blendshape), population 63.1 / 66.3, asset
1,603,013 B. Root cause, reproduction and protocol:
`results/live-bias/`. The v1 numbers above remain the
librosa-clip-protocol reference.
