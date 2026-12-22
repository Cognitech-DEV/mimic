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
