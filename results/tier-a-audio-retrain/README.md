# Tier A audio from-scratch retrain — 2026-12-26

![Tier A audio](tier_a_audio.png)

Question (Kiji): can Tier B-trained weights be fine-tuned on
MIT-clean data at the end to make the output MIT? No — fine-tuning
and distillation do not launder Tier B derivation
(`docs/license-policy.md`). This experiment measures the clean
route's cost: audio model trained **from scratch** on Tier A train
splits only. Pre-registered as `exp-tier-a-audio-retrain` in
`results/experiment-registry/registry.csv` (prediction committed
before the run, 97c9ba0): Tier A CV 55–65% (point 60), CREMA-D eval
40–52% (point 46, i.e. −5.6pt vs shipped audio 51.6%); kill if
CREMA-D <40% or CV <50%.

## Method

- Data (Tier A, CC BY 4.0, attribution in `NOTICE`): Emozionalmente
  official **train** split + EmoDB shipped **train** split, 6-class
  (surprise/boredom dropped): 3,989 clips / 279 actors
  (3,730 + 259). Emozionalmente dev/test and EmoDB test untouched
  (certification reserve; script reads only train split files).
- Features: rich functionals (`harness/phase2_pair2_extract.py`,
  161-dim) + A2 per-actor neutral enrollment normalization.
  Whole-clip protocol; streaming sensory numbers unmeasured.
- Models: LightGBM primary (config pre-selected from phase-2 pair 2
  A7), logreg C=0.5 secondary. No selection on the test side.
  Architecture/hyperparameters informed by Tier B experiments are
  the weak-derivative grey zone marked in `docs/license-policy.md`.
- Evaluation: (1) 5-fold speaker-grouped CV OOF inside Tier A
  train; (2) frozen final model on consumed CREMA-D eval actors
  1081–1091, 902 clips, aggregate only (CREMA-D: Cao et al. 2014,
  ODbL/DbCL attribution). Script: `harness/tier_a_audio_retrain.py`
  (pop-os, 3 nice workers; extraction 32 s, total wall 113 s).

## Results (audio-only, whole-clip)

| model | Tier A CV OOF | CREMA-D eval enrolled | CREMA-D eval population |
|---|---|---|---|
| LightGBM (primary) | **54.2%** [51.7, 56.6] | **43.7%** [39.5, 49.1] | 25.2% [22.0, 29.2] |
| logreg (secondary) | 53.9% [51.3, 56.3] | 45.9% [40.1, 52.4] | 28.3% [25.7, 30.9] |
| shipped audio (CREMA-D-trained, Tier B) | — | 51.6% (sensory-baseline formal) | 47.3% |
| rich audio CREMA-D-trained (pair2 A7, val*) | — | 58.5% | — |

CIs are actor-cluster bootstrap 95% (Wilson in `results.json`).
Per-corpus CV: EmoDB 71.8% / Emozionalmente 53.0% (LGBM).
Per-class recall on CREMA-D enrolled (LGBM): ANGRY 64, DISGUST 25,
FEAR 9, HAPPY 31, NEUTRAL 80, SAD 58. ECE: CV 0.118, CREMA-D
enrolled 0.199 (LGBM).

## Verdict

- Kill criterion **not triggered** (CREMA-D 43.7 ≥ 40, CV 54.2 ≥
  50): the Tier A audio route is viable, at a measured licence cost
  of **−7.9pt** vs shipped Tier B-trained audio on the same eval
  pool (43.7 vs 51.6), −14.8pt vs the rich Tier B-trained reference.
  Prediction error −2.3pt (predicted −5.6); CV landed just below
  the predicted range (54.2 vs 55–65).
- **Enrollment is load-bearing cross-corpus**: population (no A2)
  collapses to 25.2% — per-actor neutral normalization is what
  carries Italian/German training to English eval at all. An
  audio-led shipped configuration must treat enrollment as
  mandatory, not optional.
- FEAR (9%) and DISGUST (25%) do not transfer cross-lingually with
  these functionals; ANGRY/NEUTRAL/SAD carry the score.
- Logreg transfers slightly better than LightGBM here (45.9 vs
  43.7) at equal CV — recorded as a hypothesis for Tier A-side
  model selection next round, **not** selected on CREMA-D.
- This is audio-only. Fused/face numbers, streaming sensory
  metrics, and any ≥80 claim are not made here. Face branch MIT
  options: `docs/license-policy.md`.
