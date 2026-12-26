# Model card: emotion_classifier.json (blendshape logreg, phase-1)

- File: `emotion_classifier.json`, 18,968 bytes,
  SHA-256 `6fa362061b584dec5267f484589656685996c3a1126b46274141a6488e305269`
- Identical copy of `app/src/main/assets/emotion_classifier.json`
  (asset-missing fallback in the app).
- Model: logistic regression on MediaPipe blendshape mean+peak
  (104 dims), 6 classes, with standardization mean/scale.
- Training data: CREMA-D only, no RAVDESS. Provenance field inside
  the file says actors 1001-1015; NOTICE/shipped-weights report say
  1011-1015 — discrepancy recorded here, file provenance quoted
  verbatim, not resolved.
- Metrics: 60.0% face-only on then-fresh CREMA-D actors 1021-1025
  (410 clips, zero tuning; `results/shipped-weights/`). NEUTRAL
  recall 30% weakest.
- Licence (inherited upstream, NOT MIT): CREMA-D ODbL 1.0 / DbCL 1.0,
  attribution (Cao et al. 2014); treat downstream use as
  ODbL-encumbered. Encoder MediaPipe Apache-2.0.
- Reproduce: training script not archived as a standalone exporter;
  evaluation `harness/shipped_weights_eval.py`.
