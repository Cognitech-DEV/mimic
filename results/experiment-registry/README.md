# Experiment registry

Pre-registration and prediction audit for AI research experiments,
per [docs/rsi-protocol.md](../../docs/rsi-protocol.md). One row per
experiment in `registry.csv`. A row is created **before** the
experiment runs and completed after; predictions are never edited
retroactively.

## Fields

| Field | Meaning |
|---|---|
| `id` | Stable slug; `hist-` = backfilled history, `prop-` = proposed. |
| `date` | Registration date (run date for backfilled history). |
| `pair` | Academic+engineering pair the experiment belongs to, or `next-pair-candidate`. |
| `track` | `academic` / `engineering` / `protocol`. |
| `hypothesis` | One falsifiable sentence: what changes, what improves. |
| `family` | Hypothesis family: data / features / model / protocol / engineering / calibration. Prediction errors are aggregated per family (strategy recursion). |
| `predicted_gain_pt` | Expected Pareto gain in point-equivalents (pt-eq), registered before the run. Accuracy gains are accuracy points on the stated data layer; speed/sensory/decision-value gains are converted with weights declared in `notes` pre-run. |
| `predicted_cost_gpu_h` | Expected GPU hours. |
| `predicted_cost_human_min` | Expected human minutes (design, runs, review, device work). |
| `score` | `predicted_gain_pt / (predicted_cost_gpu_h + predicted_cost_human_min)`. Cost index, not a time sum: 1 human minute = 1 GPU hour = 1 unit, pricing human attention as the scarce resource. |
| `kill_criterion` | Pre-stated result at which the experiment is abandoned and archived as a negative. |
| `verifier` | The measurement that decides success: metric, split, sample. |
| `data_layer` | T1 certification / T2 natural / T3 live-stream (rsi-protocol), or dev / val\* for acted-corpus work. Every gain number is meaningless without it. |
| `status` | `proposed` / `running` / `completed` / `killed`. |
| `actual_gain_pt` | Measured gain, same units and layer as predicted. |
| `actual_cost_gpu_h`, `actual_cost_human_min` | Measured costs; `n/a (not recorded)` if honestly unknown. |
| `prediction_error_pt` | `actual_gain_pt − predicted_gain_pt`, signed. |
| `verdict` | Adopted / rejected / killed, and what it does **not** claim. |
| `notes` | Conversion weights, caveats, CI, links to `results/<topic>/`. |

## Filling rules

1. Register before running: hypothesis, family, predicted gain,
   predicted costs, score, kill criterion, verifier, data layer.
   No registration, no run — except labelled exploration (theory
   queue), which still may not make adoption claims.
2. Predictions are immutable. Corrections happen by completing the
   row and, if needed, registering a new row.
3. Backfilled historical rows mark all prediction fields
   `retrospective/n-a`. Inventing a past prediction is prohibited;
   unknown actual costs are `n/a (not recorded)`, never estimated
   after the fact.
4. Gains carry their data layer and uncertainty. Acted-corpus
   numbers are relative baselines; consumed validation sets are
   val\*, never clean validation; offline whole-clip numbers are
   not streaming numbers until T3 measures streaming.
5. No row may claim clean ≥80% unless its verifier is a T1
   certification set that never entered selection
   (anti-Goodhart rule 1). Current clean headline remains val
   76.1% (902 clips, CI ≈ ±2.8pt clip-level, wider after actor
   clustering); pair-2 dev 83.6% / val\* 80.6% is uncertified.
6. RAVDESS-derived data never enters this repo; aggregate metrics
   only.
7. At pair close, the joint Pareto review reads prediction errors
   per family and discounts/promotes that family's next predicted
   gains (strategy recursion), then re-scores the proposed queue.

## Current proposed queue (registered 2026-12-26, not yet run)

Ranked by score. Score ranks; dependency gates schedule (below).

| Rank | id | Pred. gain (pt-eq) | GPU h | Human min | Score |
|---|---|---:|---:|---:|---:|
| 1 | prop-streaming-consistency | 3.0 | 2 | 240 | 0.01240 |
| 2 | prop-rich-audio-dynamics-streaming | 2.2 | 4 | 480 | 0.00455 |
| 3 | prop-fusion-calibration | 0.8 | 0.5 | 180 | 0.00443 |
| 4 | prop-t1-certification-set | 2.0 | 1 | 600 | 0.00333 |
| 5 | prop-gnm-delegate-hybrid | 1.5 | 1 | 480 | 0.00312 |
| 6 | prop-audio-improvement | 0.9 | 6 | 360 | 0.00246 |
| 7 | prop-t2-natural-collection | 2.5 | 2 | 1200 | 0.00208 |
| 8 | prop-fear-targeted-data | 1.2 | 2 | 600 | 0.00199 |

### Ranking rationale

- **Streaming consistency first** by a wide margin: live accuracy is
  unmeasured, perceived quality disagrees with the offline number,
  and the uncalibrated FEAR 303/639 observation says the fidelity
  gap is still open. It is also the verifier every later streaming
  claim needs — without a T3 five-number baseline, ranks 2 and 3
  cannot be judged live at all.
- **Rich audio + dynamics streaming port second**: pair 2 already
  paid for the dev gain (+3.3pt vs re-run control); the open
  question is only how much survives streaming windows. Predicted
  retention is discounted to ~2/3, and its kill criterion fires if
  under 1.0pt survives. It depends on rank 1's verifier, which the
  score order already respects.
- **Fusion/calibration third**: smallest absolute gain, near-zero
  cost, and it attacks ECE/false alarms — the sensory side of the
  complaint — not just accuracy. Cheapest-first tiebreak territory.
- **T1 certification set fourth by score, but gated earlier**:
  its 2.0pt-eq is decision value, not accuracy. No configuration
  can be certified ≥80% without fresh actors, and assembly has
  long lead time (licence, consent, sizing for CI half-width
  ≤2pt after actor clustering), so assembly starts in parallel
  with ranks 1–3 despite the lower score. This is the dependency
  override the protocol requires to be written down.
- **GNM delegate/hybrid fifth**: real Pareto value (7.8–8.5 fps
  CPU vs MediaPipe 24.8–29.3 fps; true GPU fps unmeasured) but it
  buys speed for the research path, not live quality for the
  shipped path. The ≥10 fps sustained gate from AGENTS.md is its
  kill criterion verbatim.
- **Audio improvement sixth**: audio is the weakest modality
  (shipped estimator val 51.1%), but pair 2's rich functionals
  already harvested the easy gain (dev 56.4 → 64.4), so the next
  representation step is discounted and GPU-heavier. Any pretrained
  encoder needs a licence check before it can be adopted.
- **T2 natural collection seventh by score, protocol design
  early**: highest validity value long-term (acted→natural gap is
  unmeasured) and highest human cost. Consent/labelling design can
  start now; collection waits until T1/T3 instruments exist so T2
  data lands in a measurement system that can use it.
- **FEAR-targeted data last**: FEAR is the binding class
  (recall ≈50%, fused val\* 54.5%), but targeted data is slow,
  human-expensive, and its gain is capped by label geometry in
  acted data; ranks 2, 3, and 6 all move FEAR as a side effect
  first. The known dev-tuned FEAR bias (+0.2) stays unshippable
  without fresh actors — data over thresholds.

Suggested next pair composition from this queue: academic =
fusion/calibration (rank 3) with audio improvement (rank 6) as the
second cell; engineering = streaming consistency (rank 1) then
rich-audio/dynamics port (rank 2). T1 assembly (rank 4) runs in
parallel as a protocol track. Adoption decisions wait for both
sides, per the pair-completion rule.

## Backfilled history

Two rows, both 2026-12-24, predictions `retrospective/n-a`:
phase-2 pair 2 (+3.3pt dev vs re-run control; val\* 80.6% consumed,
no clean ≥80% claim) and live-bias (+44.3pt simulated
unenrolled→population under live protocol; enrolled 75.1% vs
clip-protocol 76.1%; live on-device accuracy still unmeasured).
They exist so the registry starts with the two most recent
decisions in the same schema, not to manufacture a prediction
track record.
