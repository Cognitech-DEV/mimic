# Research results

Aggregate metrics and plots for later paper writing. Raw datasets are
never stored here: RAVDESS (CC BY-NC-SA 4.0) is used locally for
evaluation only; only aggregate statistics derived from it are kept.

- `emotion-loao/` — leave-one-actor-out emotion baselines (8 actors,
  480 clips): calibration effect, face vs voice, fusion.
- `window-fusion/` — sliding-window size and fusion scheme sweep
  (face/audio windows 0.5-4 s, late vs early fusion) with plot.
- `system-eval/` — end-to-end streaming evaluation, the compass.
- `glr-precision/` — GNM GLR edge_xxs weight-only quantization
  (fp32/fp16/int8 per-channel) size, latency, landmark deviation.

Process and reasoning: `DECISIONS.md`. Scripts live in `../harness/`. Numbers are acted-emotion relative
baselines, not real-world accuracy claims.
