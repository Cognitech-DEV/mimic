# Model card: phase2_models.bin (v2, shipped app asset)

- File: `phase2_models.bin`, 1,603,013 bytes,
  SHA-256 `c575655f19ca02836bbe777283339b95680d2181dc4601c0d0574d3ecb511bb6`
- Identical copy of the shipped app asset
  `app/src/main/assets/phase2_models.bin` (same hash); published here
  under the weights-sharing rule (2026-12-26).
- Contents: dual-calibration (enrolled + population) GNM and
  blendshape face HGB models + audio logreg, fusion w=0.5,
  population neutral-calibration defaults, blendshape name order.
  Kotlin inference: `emotion/Phase2Models.kt`.
- Training data: CREMA-D actors 1001-1080 (6,540 clips); audio
  trained on the app streaming estimator over the live segment
  protocol (v2 live-bias fix, `results/live-bias/`).
- Base encoders: MediaPipe Face Landmarker + GNM GLR (Apache-2.0).
- Metrics (CREMA-D val actors 1081-1091, 902 clips, consumed pool;
  whole-clip/live-segment protocol simulation, not live accuracy):
  enrolled fused 75.1% (GNM) / 73.4% (blendshape); population
  63.1% / 66.3%. v1 librosa-clip protocol reference: fused
  76.1% / 74.3%, audio 51.1% (`results/phase2-export/`).
- Licence (inherited upstream, NOT MIT): trained on CREMA-D
  (Cao et al. 2014), database ODbL 1.0 + contents DbCL 1.0.
  Redistribution: attribution required; share-alike reading for
  derivative databases noted in `docs/license-policy.md` — treat
  downstream use as ODbL-encumbered. Encoders Apache-2.0.
- Reproduce: `harness/export_phase2_models.py` (pop-os harness).
