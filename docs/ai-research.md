# AI research: how Mimic improves

The AI research process behind the numbers in
[README.md](../README.md). Rules are codified in
[AGENTS.md](../AGENTS.md) and [research-plan.md](research-plan.md);
every iteration's evidence is in [`results/`](../results/) and its
reasoning in [`results/DECISIONS.md`](../results/DECISIONS.md).

![AI research loop](../results/experiment-matrix/self_improve_loop.png)

## The AI research loop

When an experiment group ends below target, it does not repeat with
tweaked knobs. It enters the AI research loop:

1. **Diagnose** — stratify the failure (per-class, per-actor,
   per-modality prediction collapse) before proposing anything.
2. **Hypothesize** — at least three hypotheses from different
   families (data, features, model, protocol, engineering), so the
   search cannot tunnel into one family's local optimum.
3. **Matrix cells** — each hypothesis becomes a cell in the experiment
   matrix ([`results/experiment-matrix/matrix.csv`](../results/experiment-matrix/matrix.csv)),
   scored on all result dimensions, not accuracy alone: accuracy,
   speed, compute cost, data cost, robustness, latency-to-accuracy.
4. **Cheapest first** — run cells in cost order; a cheap negative
   result with a mechanism is a successful cell.
5. **Pareto gate** — adoption requires moving the Pareto frontier
   (accuracy × speed × cost); a cell dominated on all dimensions is
   rejected however interesting.
6. **Archive negatives** — rejected cells keep their plot, data, and
   mechanism explanation, so they are never re-tried blindly.
7. **Escalate** — two loops totaling <1pt improvement escalates to the
   for a direction decision with evidence instead of burning compute.

Bookkeeping soundness (accuracy bounds, fusion-weight convexity,
Pareto dominance irreflexivity/transitivity) is proved in Lean 4
([`verification/ExperimentMatrix.lean`](../verification/ExperimentMatrix.lean)).
Empirical numbers are measurements; Lean verifies the arithmetic
around them cannot silently lie.

## Alternating pairs, decisions only after both sides

The AI research alternates **academic** groups (accuracy: data,
features, models) and **engineering** groups (speed/cost: quantization,
delegates, scheduling, live parity), final goal high speed **and**
high accuracy on the Pareto frontier.

**Pair-completion rule:** adoption and direction decisions happen only
after both sides of an academic+engineering pair complete, in a joint
Pareto review. Deciding after one side alone misleads: in pair T2 the
cheap blendshape path looked dominant; by pair 4 the ordering had
reversed once domain-matched training data existed. A single-side
verdict would have killed the path that later won.

Every group result is recorded when the group finishes —
matrix update, evolution plot, verdict vs target — never batched
silently into the repo.

## Measurement discipline (the rules that saved the project)

- **Dual numbers.** Every claim reports dev **and** held-out
  validation. Origin: dev 80.6% that was really validation 39.0%
  (gap −41.6pt). Target history: ≥80% dev → dual (dev ≥80% and
  gap ≤15pt) → held-out validation ≥75% on frozen actors.
- **Fusion three numbers.** Every group reports face-only, audio-only,
  and fused (log-linear, weight sweep). A face-only number alone is
  incomplete.
- **Data separation.** Research/calibration data and validation data
  stay separate; validation actors are consumed per round and never
  reused for tuning. When no fresh actors remain (phase-2 pair 2),
  the primary metric demotes to dev CV and the consumed set is
  reported as val\* — explicitly not a zero-tuning claim.
- **Actor-disjoint splits only** (leave-one-actor-out / grouped CV);
  feature selection and calibration inside the fold (leakage
  corrections were needed twice and are recorded).
- **Acted numbers are relative baselines**, never real-world accuracy
  claims; sample size, split, and caveats travel with every number.
- **Quantization claims** require measured deviation vs the fp32
  reference (mean/p95/max), size, and latency with hardware stated;
  desktop latency never extrapolates to phones — device claims need
  device logs.
- **Corpus roles are fixed in advance**: CREMA-D is the training and
  frozen-validation corpus; RAVDESS is a local cross-corpus reference
  reported in aggregate metrics only.

## Recursive decomposition and experiment registry

[rsi-protocol.md](rsi-protocol.md) adds a recursive decomposition
discipline inside this loop — error, fidelity, and strategy
recursion; `Solve(P)` leaves with verifier + kill criterion;
pre-registered predicted gains scored against cost in
[`results/experiment-registry/`](../results/experiment-registry/);
T1/T2/T3 sample layers with a five-number live report. It extends
the loop above; it does not replace it. ("RSI" there names the
recursive method only — the process is AI research.)

## The actual iteration history

| Stage | What was tried | Result | Verdict |
|---|---|---|---|
| Baseline | Rule-based emotion on blendshapes, RAVDESS LOAO | 33.5% dev | Rules don't generalize; harness first |
| Learned | Blendshape logreg + calibration | 51.5% dev | Calibration mechanism transfers, weights don't |
| Voice rescue | Audio-only + log-linear fusion | 70.0% dev fused | Fusion mandatory from here on |
| Windows | Face/audio sliding-window sweep | 3 s × 4 s = 68.8% | Async dual windows, VAD-aligned audio |
| GNM solver | GLR → ALS expression fit → classifier | Face 61.0% dev, FEAR 28/64 vs 1/64 | Expression space wins where blendshapes are blind |
| M2 / GB-cal | Gradient boosting + per-actor calibration | 75.4% dev fused | Calibration essential for GB, hurts logreg |
| T2 + E1 | Full-window blendshape; ROI tight crop | 75.4% @28.5 ms; crop 70.2% | Cheap path Pareto-best then; crop rejected (distribution shift) |
| Pair 2 | GNM full-window; keyframes; solver warm start | 77.5% dev; keyframes dominated; solve 3.4 ms | GNM comeback; keyframes rejected |
| Cross-corpus | Frozen config on held-out CREMA-D | 77.5% → 40.6%, fusion harmful | Gap is the binding constraint, not dev points |
| Pair 3 | Domain-robust features + XNNPACK/fp16 asset | Dev 80.6%, val 39.0%, gap −41.6pt | Fake 80 exposed; feature-level fixes exhausted |
| Pair 4 | Multi-corpus training + L2 semantic features | Dev 74.2%, val 69.1%, gap −5.1pt | Data match heals gap; direction: MediaPipe default, GNM research path |
| Phase-1 retro | Retrospective + phase-2 plan | In-app model 60.0% face-only | Target re-aimed: frozen-actor val ≥75% |
| Phase-2 pair 1 | Full CREMA-D (80 actors) + GLR resolution study | **Val 76.1% frozen actors**; downscaling undeployable | Target met; data scale was the lever |
| Export | Classifier export to app + enrollment | Export = sklearn (Δ0.0), 0.8 MB parameters | 76.1% configuration running on device |
| Live bias | Live-protocol reproduction + factor fixes | 18.8% → 75.1% enrolled (simulated) | Protocol parity is its own experiment |
| Phase-2 pair 2 | Rich audio functionals + face dynamics | Dev 83.6%, val\* 80.6% (consumed) | Gains real; ≥80 certification needs fresh actors |

![Cumulative evolution](../results/experiment-matrix/experiment_evolution.png)

## What the AI research produced besides accuracy

- **Negative results with mechanisms**: ROI crop, keyframes,
  3,447-dim dynamics at small n, shape-only audio, int8 GLR,
  GLR downscaling, custom kernels (simulation says no) — each closed
  with evidence instead of opinion.
- **Engineering verdicts from the same matrix**: fp16 GLR adopted
  (0.03px deviation), XNNPACK adopted (~4× desktop ratio), solver
  warm start adopted, frame reuse identified as strongest software
  lever but gated on a staleness experiment, delegate speedup
  identified as the only large speed lever pending device logs.
- **Process failures converted into rules**: leakage → in-fold
  selection rule; fake 80 → dual numbers; corpus-role drift → fixed
  corpus roles; live bias → protocol-parity reproduction; unopenable
  app → crash capture + startup guard; unanswerable field log →
  lifecycle debug log with collection gate.

## Current frontier and next levers

Accuracy frontier: val 76.1% on frozen actors,
dev 83.6% / val\* 80.6% uncertified. Speed frontier: MediaPipe
real-time; GNM GLR CPU 7.8–8.5 fps on Fold8, GPU/NNAPI delegate
verdict pending device benchmark logs.

Next, cheapest first: live-parity export of pair-2 gains (rich audio +
dynamics from streaming windows); FEAR-specific data (the binding
class on every modality); a fresh-actor corpus to certify ≥80%;
delegate/scheduling engineering once device numbers land. Theory
queue (representation geometry, temporal dynamics, fusion under
modality dropout, calibration preconditions, micro-expression
exploration, solver identifiability, lip-reading transfer) runs in
parallel per [research-plan.md](research-plan.md) — exploration only
until a gate measurement says otherwise.
