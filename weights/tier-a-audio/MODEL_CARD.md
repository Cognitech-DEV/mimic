# Model card: Tier A audio retrain (weights NOT persisted)

- Status: **no weight file published — artifact was never saved.**
  The 2026-12-26 experiment trained in memory and archived metrics
  only. Bookkeeping gap, not licence withholding: training data is
  CC BY 4.0, so exported weights could be shared with attribution
  (and the project code around them is MIT).
- Config: rich audio functionals (161-dim) + A2 per-actor neutral
  enrollment; LightGBM primary, logreg C=0.5 secondary.
- Training data: Emozionalmente official train + EmoDB train
  splits, 3,989 clips / 279 actors, 6 classes; dev/test untouched.
- Metrics: speaker-grouped CV 54.2% [51.7, 56.6] (LightGBM);
  consumed CREMA-D eval enrolled 43.7% [39.5, 49.1], population
  25.2% (`results/tier-a-audio-retrain/`).
- Licence: Emozionalmente + EmoDB, both CC BY 4.0 — attribution in
  `NOTICE` / `THIRD_PARTY_NOTICES.md`.
- Reproduce / re-export: `harness/tier_a_audio_retrain.py` (pop-os).
  Any re-run must dump weights + update this card (size/SHA-256)
  in the same commit, per the weights-sharing rule.
