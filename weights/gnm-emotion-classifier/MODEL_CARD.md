# Model card: gnm_emotion_classifier.json (GNM expression logreg)

- File: `gnm_emotion_classifier.json`, 20,286 bytes,
  SHA-256 `b80f0eb1f8debfa6694fa49d3f35152223a37c9487387e397653e48677656687`
- Identical copy of `app/src/main/assets/gnm_emotion_classifier.json`.
- Model: logistic regression on GNM expression mean+|peak|
  (350 free dims, selected features in file), 6 classes.
- Training data: CREMA-D actors 1001-1015 only (provenance field in
  file); no RAVDESS data.
- Metrics: no standalone archived metric for this exact artifact
  was found in `results/`; related GNM-expression experiments are
  in `results/DECISIONS.md` (200-dim expression features 61.0%
  RAVDESS LOAO — different config, not this file's number).
- Licence (inherited upstream, NOT MIT): CREMA-D ODbL 1.0 / DbCL 1.0,
  attribution (Cao et al. 2014); treat downstream use as
  ODbL-encumbered. GNM encoder Apache-2.0.
- Reproduce: `harness/train_gnm_classifier.py`.
