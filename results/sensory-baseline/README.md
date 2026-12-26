# Sensory baseline + streaming consistency (T3, 2026-12-26)

Question: clip accuracy is the development compass, but what does the
live estimator *feel* like — false alarms while neutral, label
flicker, time to settle on the truth, confidence honesty — and how
much accuracy does the streaming protocol itself cost versus the
whole-clip protocol behind the reported numbers?

![Sensory baseline](sensory_baseline.png)

## Five-number baseline (streaming simulation)

| metric | enrolled | population | definition |
|---|---|---|---|
| fused accuracy, final stride | 69.1% [64.4, 73.4] | 54.0% [49.1, 58.8] | Wilson 95% CI, n=404 clips |
| NEUTRAL false alarms | 27.9 /min [25.8, 30.4] | 28.4 /min [26.6, 30.5] | merged events (0.5 s gap) per minute of true-neutral, 2.15 min observed |
| label switches | 37.5 /min [34.7, 40.4] | 34.3 /min [31.8, 37.1] | user-visible changes per minute, all clips |
| time-to-correct | median 0.75 s, 24.0% censored | median 0.75 s, 39.9% censored | first of ≥2 consecutive correct strides; censored = never settles within clip |
| ECE (streaming steps) | 0.255 [0.226, 0.288] | 0.311 [0.278, 0.347] | 10-bin top-label ECE over 3,806 strides |

Sensory CIs are clip-resample bootstrap 95% (1,000 resamples).
Restricted-mean time-to-correct (censored counted at clip duration):
1.19 s enrolled / 1.44 s population. Mean confidence 0.79 / 0.74
against step accuracy 53.4% / 42.9% — the estimator is strongly
overconfident early in a clip, which is where most strides live.

## Streaming vs whole-clip delta (same clips, same models)

| state | whole-clip fused | streaming final stride | delta | step accuracy (all strides) | whole-clip ECE → streaming ECE |
|---|---|---|---|---|---|
| enrolled | 69.3% [64.6, 73.6] | 69.1% | −0.2 pt | 53.4% | 0.123 → 0.255 |
| population | 56.2% [51.3, 61.0] | 54.0% | −2.2 pt | 42.9% | 0.146 → 0.311 |

Face / audio whole-clip: enrolled 61.6 / 51.0, population 45.8 / 50.3.
Reading: by the final stride the streaming protocol has essentially
caught up with whole-clip features when enrolled (−0.2 pt, inside
noise); the cost of streaming is not final accuracy but the
trajectory — the first ~1 s is near-chance-to-mediocre (step accuracy
53%), the label changes roughly every 1.6 s, and confidence is
calibrated for whole-clip inputs, not for partial windows (ECE
doubles). Population calibration pays both costs plus a real
final-stride penalty and a 40% never-settles rate. Any UI smoothing /
hysteresis / confidence-tempering work should be judged against the
four sensory numbers, not final accuracy.

The NEUTRAL false-alarm rate needs its caveat in the same breath:
28/min is measured over 2.15 minutes of acted neutral *sentences*
(cold start included in every clip), not steady-state neutral. It is
an upper-bound-flavoured baseline for protocol comparison, not a
predicted field rate. A long-form neutral recording is required to
measure the steady-state rate; none exists in the harness tree.

## Formal full-tree baseline (pop-os, 2026-12-26)

Same protocol and model family, re-run on pop-os against the full
`phase2/` tree: **train actors 1001–1080 (n=6,540 clips), eval actors
1081–1091 (n=902 clips, 8,774 strides)**. **The eval pool is the
already-consumed val pool** — this run is a sensory-baseline
measurement at full training scale, not a new certification, and no
clean ≥80 claim is made or implied. Speech gate open on 64.1% of
strides.

![Sensory baseline, subset vs formal](sensory_baseline_formal.png)

| metric | enrolled | population | definition |
|---|---|---|---|
| fused accuracy, final stride | 74.2% [71.2, 76.9] | 62.6% [59.4, 65.7] | Wilson 95% CI, n=902 clips |
| NEUTRAL false alarms | 25.6 /min [24.5, 26.9] | 25.4 /min [23.7, 27.4] | merged events (0.5 s gap) per minute of true-neutral, 5.07 min observed |
| label switches | 33.1 /min [31.3, 35.1] | 35.1 /min [33.2, 37.0] | user-visible changes per minute, all clips |
| time-to-correct | median 0.75 s, 21.1% censored [18.4, 23.7] | median 0.75 s, 29.3% censored [26.4, 32.2] | first of ≥2 consecutive correct strides |
| ECE (streaming steps) | 0.168 [0.147, 0.189] | 0.162 [0.142, 0.184] | 10-bin top-label ECE over 8,774 strides |

Sensory CIs are clip-resample bootstrap 95% (1,000 resamples).
Restricted-mean time-to-correct: 1.22 s enrolled / 1.39 s population.
Mean confidence 0.72 / 0.63 against step accuracy 55.5% / 47.2% —
still overconfident on partial windows, less so than the subset run.

Streaming vs whole-clip (same clips, same models): enrolled
whole-clip fused 75.5% [72.6, 78.2] → streaming final stride 74.2%
(delta −1.3 pt), ECE 0.047 → 0.168; population 63.1% [59.9, 66.2] →
62.6% (delta −0.4 pt), ECE 0.054 → 0.162. Face / audio whole-clip:
enrolled 67.5 / 51.6, population 55.1 / 47.3. The subset run's
pattern (enrolled delta ≈ 0, population −2.2 pt) does not repeat at
full scale; both deltas are small against their Wilson CIs, and the
durable streaming cost remains the trajectory (step accuracy
55.5% / 47.2%, a label change roughly every 1.8 s, ECE ~3.5× the
whole-clip value), not final-stride accuracy.

Subset → formal is **not** a controlled ablation: training data grew
~5× *and* the eval pool changed (1016–1020 → consumed 1081–1091), so
the accuracy gain (+5.1 pt enrolled, +8.6 pt population) and the ECE
drop (0.255 → 0.168 enrolled, 0.311 → 0.162 population) cannot be
attributed to scale alone. What carries over across both runs:
NEUTRAL false alarms ~25–28/min under this cold-start protocol,
median time-to-correct pinned at 0.75 s with a 21–40% never-settles
tail, and label flicker in the low-to-mid 30s/min. Those are the
numbers UI smoothing / hysteresis / confidence-tempering work should
be judged against. Data: `results_formal.csv`; chart script
`harness/make_sensory_baseline_plot.py --subset-csv results.csv`.
CREMA-D attribution below applies to this section equally.

## Protocol and data layer (read before quoting)

- Data layer (subset run above): **streaming simulation on CREMA-D
  derived sequences, actors 1016–1020 eval (n=404 clips, 3,806
  strides), models trained on actors 1001–1015 (n=1,217)**. That run
  is *not* the consumed val 1081–1091 pool and *not* the shipped
  asset: the full `phase2/` tree (train 1001–1080 / val 1081–1091)
  lives on pop-os, while the VM harness tree holds GNM sequences
  only for actors 1001–1020. Absolute accuracy there (69.3 enrolled
  whole-clip) is therefore below the reported val 75.1/76.1 mainly
  through 5× less training data; the *deltas and sensory rates* are
  the deliverable. The formal section above is the same measurement
  on the full tree, whose eval pool *is* the consumed val pool. No
  clean ≥80 claim is made or implied by either run.
- Models: shipped-config family — GNM HGB (top-200 variance) + audio
  logreg on the exact app estimator, dual enrolled/population
  calibration, log-linear fusion w=0.5 (`harness/streaming_consistency.py`
  reuses `export_phase2_models.py` transforms and
  `app_audio_features.py`).
- Streaming: 250 ms stride from 0.25 s; face trailing 3 s at ~7.5 fps
  (extracted sequences are ~15 fps, subsampled ×2 = live GNM rate);
  audio trailing 2.5 s voiced segment ending at last voiced frame,
  speech gate (≤1.2 s since voiced, ≥20 voiced frames, ratio ≥0.2,
  else face-only). Enrolled stats from the eval actor's neutral clips,
  leave-one-clip-out.
- Metric definitions: `harness/sensory_metrics.py` (pure functions,
  self-test via `python sensory_metrics.py`); also wired into
  `harness/system_eval.py` output as `sensory_*` CSV rows (RAVDESS
  LOAO aggregate cross-check there: FAR 13.3/min, switches 23.3/min,
  TTC median 1.5 s / 26% censored, ECE 0.245 — aggregate only, data
  stays local).

## Not covered

Blendshape path (no per-frame blendshape sequences in the harness
tree, aggregates only); MediaPipe LIVE_STREAM smoothing; camera
framing/GLR crop; mic gain/AGC; spontaneous speech; enrollment from
continuous speech; decision-time compute latency; steady-state
(long neutral span) behaviour; live on-device accuracy — still
unmeasured. The pop-os full-tree re-run (train 1001–1080, eval
1081–1091) is the formal section above; the script accepts
`--train-actors/--eval-actors/--harness`.

Files: `results.csv`, `sensory_baseline.png` (subset),
`results_formal.csv`, `sensory_baseline_formal.png` (formal,
subset-vs-formal comparison); scripts `harness/sensory_metrics.py`,
`harness/streaming_consistency.py`,
`harness/make_sensory_baseline_plot.py`.

Attribution: CREMA-D (Cao et al. 2014), ODbL 1.0 / DbCL 1.0,
https://github.com/CheyneyComputerScience/CREMA-D — derived aggregate
metrics only, no raw or per-clip data redistributed.
