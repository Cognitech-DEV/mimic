# Cross-corpus validation: RAVDESS -> CREMA-D (first run)

Protocol: freeze on RAVDESS, evaluate on CREMA-D without tuning
(results/DECISIONS.md 2026-12-23). Shared 6 classes; per-actor
neutral-baseline-calibrated clip-mean blendshapes (28 features);
face path only, no audio fusion. CREMA-D subset: actors 1001-1010,
807 clips (10 of 91 actors; full download pending need).
RAVDESS side: 352 clips / 8 actors in the current fixture.

| condition | corpus | subset | clips | accuracy |
|---|---|---|---|---|
| logreg | RAVDESS | LOAO reference | 352 | 61.6% |
| logreg | CREMA-D | all | 807 | 44.7% |
| logreg | CREMA-D | face vote agrees | 550 | 45.6% |
| logreg | CREMA-D | face agreement >=70 | 324 | 51.5% |
| rule weights | CREMA-D | all | 807 | 31.6% |
| rule weights | CREMA-D | face vote agrees | 550 | 46.2% |
| rule weights | CREMA-D | face agreement >=70 | 324 | 46.3% |

Findings:

- Cross-corpus gap is real: -17pt for the frozen logreg
  (61.6 -> 44.7). Acted-corpus LOAO numbers overstate deployment
  accuracy; this gap is the number to close.
- NEUTRAL recall is 0% for logreg on both corpora: baseline
  subtraction maps neutral clips to ~zero vectors, which the
  classifier assigns to FEAR. Calibration design flaw, visible
  only because per-class recall is reported.
- FEAR is heavily over-predicted cross-corpus (ANGRY->FEAR 93,
  NEUTRAL->FEAR 87 of 807): the RAVDESS fear signature
  (eyeWide/browInner) fires on CREMA-D speech articulation.
- Rule weights collapse to NEUTRAL on CREMA-D (feature magnitude
  shift across corpora/framing) while HAPPY (127/138) and NEUTRAL
  (117/117) stay near-perfect: smile is the only corpus-stable
  rule feature at current thresholds.
- Perceived-label cleanliness matters: restricting to
  face-agreement >=70 clips raises logreg to 51.5%. Intended
  labels alone understate the system on ambiguous clips.

Reproduce: harness/download_cremad.py, harness/extract_cremad.py
(--actors subset supported), harness/validate_cross_corpus.py.
CREMA-D attribution: Cao et al. 2014, ODbL 1.0 / DbCL 1.0.

## GNM full-window frozen fusion validation (2026-12-23)

Frozen config: GNM full-window mean+peak (766d), GB cal (select
200 on RAVDESS, leave-self-out neutral calibration), audio logreg
trained on RAVDESS, log-linear fusion w0.5 frozen. Trained on
RAVDESS 6-class subset (excl. SURPRISE); CREMA-D 807 clips /
10 actors, no parameter touched on CREMA-D. Weight curve below
is diagnostic only, not tuning.

| modality | RAVDESS LOAO (7-class ref) | CREMA-D |
|---|---|---|
| face | 69.0% | 42.8% |
| audio | 51.9% | 23.3% |
| fused w0.5 (frozen) | 77.5% | 40.6% |
| fused w0.7 (diagnostic) | — | 44.2% |

Per-class fused w0.5: ANGRY 17/138, DISGUST 38/138, FEAR 51/138,
HAPPY 59/138, NEUTRAL 114/117, SAD 49/138. Face alone: NEUTRAL
115/117, HAPPY 102/138, ANGRY 13/138, SAD 23/138.

Findings:
- Cross-corpus gap is -37 pt fused, far larger than blendshape
  path's -17 pt. Fusion HURTS cross-corpus (40.6 < face 42.8)
  because audio collapses (23.3%, near chance): RAVDESS audio
  signature does not transfer to CREMA-D sentences/recording.
- NEUTRAL/HAPPY transfer; ANGRY/SAD/FEAR face signatures do not.
  Calibration fixed the earlier NEUTRAL 0% defect (now 98%).
- Solver reproj 5.7 px on CREMA-D (better than RAVDESS 10.5):
  extraction quality is not the failure; classifier/feature
  distribution shift is.
- 80% on RAVDESS LOAO would still imply ~43% held-out at this
  gap. The target must be restated as dev + validation pair, and
  closing the gap (domain-robust features, audio retraining data,
  intensity variation) is now the binding constraint, not +2.5 pt
  on dev.

## Validation v2 (fresh actors 1011-1015, 2026-12-23)

Frozen configs, zero tuning on v2; 410 clips, 6 classes.
Baseline F0+A0: face 41.5 / audio 25.1 / fused w0.5 33.9%.
Domain-robust F3+A2 (dev-selected): face 41.2 / audio 24.4 /
fused w0.5 39.0% vs dev 80.6%, gap -41.6pt. Dual target not met.
Actors 1011-1015 now consumed; 1016-1020 reserved next round.
Detail: results/experiment-matrix/pair3-report.md.
