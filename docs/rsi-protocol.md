# RSI protocol: recursive decomposition inside AI research

This document adds a recursive problem-solving discipline to the
existing AI research process ([ai-research.md](ai-research.md),
[research-plan.md](research-plan.md)). It does not replace that
process.

**Naming.** The process is called **AI research** (Kiji, 2026-12-25).
"RSI" (recursive self-improvement) is used here only as a description
of the *method* — recursively decomposing a problem, solving the
leaves under verifiers, and feeding prediction errors back into the
search strategy. It is not the name of the project or the process,
and no claim is made that the system improves itself autonomously:
every adoption decision stays with the pair-completion Pareto review
and with Kiji. The terms "self-evolution" and "self-improvement" are
not used for this project.

## Why a separate document

`ai-research.md` describes the loop and its history;
`research-plan.md` holds the standing rules and theory queue;
`data-protocol.md` fixes corpus roles. The material below is a
different kind of object: a decomposition grammar, an experiment
scoring rule, a pre-registration discipline, and a sample-layer
definition that the experiment registry
([`results/experiment-registry/`](../results/experiment-registry/))
enforces mechanically. Folding it into any of the three existing
documents would mix history, rules, and registry schema; a separate
protocol that the others link to keeps each document single-purpose
and lets the registry cite one stable reference.

## Current state this protocol starts from (2026-12-26)

- Licence-clean frozen configuration: **val 76.1%** on frozen actors
  (902 clips, 95% CI ≈ ±2.8pt at clip level; actor clustering makes
  the effective n smaller, so the actor-level interval is wider),
  dev 78.3% under pair-1 selection. This is the only clean headline
  number.
- Phase-2 pair 2 (rich audio + face dynamics): dev 83.6%,
  **val\* 80.6% on consumed actors**. Selection happened on dev and
  the val actors were already consumed, so this is **not** a clean
  ≥80% claim and must never be reported as one.
- Binding constraints: FEAR recall ≈50% (fused val\* 54.5%), audio
  val 51.1% for the shipped estimator; both modalities bind on FEAR.
- Speed: MediaPipe 24.8–29.3 fps on device (Fold8); GNM GLR CPU
  7.8–8.5 fps; true GPU-delegate fps **not yet measured**.
- Live streaming accuracy **not measured**. Offline numbers are
  whole-clip features, not streaming estimates. One uncalibrated
  live observation (FEAR 303/639 predictions) is a symptom, not a
  measurement.
- User feedback (Kiji): perceived quality does not match the offline
  accuracy number, and the test sample is too small. Both are
  measurement-layer problems before they are model problems; the
  sample layers below exist to make them measurable.

## Three recursions

The loop recurses at three distinct levels. Naming which level a
piece of work belongs to prevents category errors (e.g. treating a
measurement mismatch as a model defect).

1. **Error recursion** — a residual error class becomes a subproblem.
   FEAR recall ≈50% is not "improve accuracy"; it decomposes into
   face-side FEAR evidence, audio-side FEAR evidence, label geometry
   (FEAR/SAD/SURPRISE confusability in acted data), and calibration
   state. Each leaf is solved or killed on its own verifier.
2. **Fidelity recursion** — a gap between the measurement and the
   thing measured becomes a subproblem. Offline clip accuracy vs
   live streaming behaviour, acted corpus vs natural expression, and
   accuracy vs perceived quality are fidelity gaps. The live-bias
   incident (offline 76.1%, live FEAR/SAD monopoly) was a fidelity
   failure, not an accuracy failure; it was found by reproducing the
   live protocol in the harness, one factor at a time.
3. **Strategy recursion** — the search policy itself is updated from
   recorded prediction errors. If a hypothesis family consistently
   over-predicts its gain, its future predicted gains are discounted;
   if a family under-predicts, it is promoted. This recursion runs
   on the experiment registry, not on intuition, and it is the only
   sense in which the process "improves itself": the *policy* is
   revised by evidence, by a human-reviewed rule.

## Solve(P): decomposition rules

Any problem P entering the loop is decomposed before work starts:

- `Solve(P)` splits P into subproblems until every leaf has
  (a) a **verifier**: the measurement that decides success, stated
  with its data layer (T1/T2/T3 below), split, and sample size; and
  (b) a **kill criterion**: a pre-stated result at which the leaf is
  abandoned and archived as a negative, without renegotiation.
- A leaf without a verifier is not an experiment; it is exploration,
  and is labelled as such (theory queue rules apply).
- Decomposition stops when a leaf is one experiment cell in the
  existing matrix sense: one factor changed against the current
  best, cheapest-first ordering preserved.
- Interactions between leaves are allowed only where theory predicts
  them, per the existing matrix rule; otherwise leaves are scored
  and run independently so gains stay attributable.
- A killed leaf returns its mechanism to the parent problem: the
  parent is re-decomposed with that branch pruned, not retried with
  tweaked knobs (existing loop rule, unchanged).

## Experiment scoring and pre-registration

Every proposed experiment is registered in
[`results/experiment-registry/registry.csv`](../results/experiment-registry/registry.csv)
**before** it runs, with:

- hypothesis and hypothesis family (data / features / model /
  protocol / engineering / calibration);
- **predicted gain**: expected Pareto gain, expressed in
  point-equivalents (pt-eq). Accuracy gains are in accuracy points
  on a stated data layer. Gains on other Pareto dimensions (speed,
  latency, sensory metrics, decision value of a certification set)
  are converted to pt-eq with weights declared in the registry row's
  notes *before* the run; conversion weights may not be chosen after
  seeing the result.
- **predicted cost**: GPU hours and human minutes, separately.
- **score** = expected Pareto gain (pt-eq) /
  (GPU hours + human minutes). The denominator is a cost index, not
  a time sum: one human minute and one GPU hour each count one unit,
  which deliberately prices human attention as the scarce resource.
  Both raw costs stay in the registry so the ranking can be
  re-derived under a different price if that assumption changes.
- kill criterion and verifier, as above.

After the run, the same row is completed with actual gain, actual
costs, **prediction error** (actual − predicted, signed, pt-eq), and
verdict. Rows are append-only: a wrong prediction is corrected by
completing the row, never by editing the prediction. Historical rows
backfilled after the fact mark prediction fields
`retrospective/n-a`; inventing a past prediction is prohibited.

Strategy recursion consumes these rows: per-family mean signed
prediction error is the discount factor applied to that family's
next predicted gains, reviewed at pair close.

Score ranks candidates; it does not schedule them blindly.
Dependency gates (a certification set must exist before any ≥80%
claim; streaming parity must exist before a streaming port can be
verified) override score order, and every override is written in
the registry README with its reason.

## Pair close: joint Pareto review

Unchanged from the existing rule, restated because the registry now
feeds it: adoption and direction decisions happen only after both
sides of an academic + engineering pair complete, in a joint Pareto
review over all result dimensions (accuracy, speed, cost,
robustness, latency-to-accuracy, and now the T3 sensory numbers).
The review also reads the pair's prediction errors (strategy
recursion) and re-scores the proposed queue. Deciding after one
side alone remains prohibited.

## Anti-Goodhart rules

Three rules, in addition to the existing measurement discipline
(dual numbers, fusion three numbers, actor-disjoint splits,
in-fold selection):

1. **The certification set never enters selection.** T1 actors are
   touched only by frozen configurations, a pre-declared number of
   times. Any look that influences a choice consumes the set; it
   then demotes to val\* and a fresh T1 is required for the next
   claim. There is no "just checking" on T1.
2. **Dev-selected numbers report their selection optimism.** When a
   configuration is chosen by maximising a dev metric over k cells,
   the reported dev number carries an optimism estimate (nested CV,
   bootstrap of the selection procedure, or at minimum the count k
   and the runner-up spread) so a dev 83.6% is never read as an
   unbiased 83.6%.
3. **Offline numbers are labelled as what they are.** Until live
   streaming accuracy is measured on T3, every offline figure is
   reported as whole-clip-feature accuracy, not streaming accuracy,
   and never as expected live quality. Acted-corpus numbers remain
   relative baselines, with data layer, n, and CI attached.

## Sample layers: T1 / T2 / T3

"The test sample is too small" decomposes into three different
samples with three different jobs. No layer substitutes for another.

- **T1 — certification.** Fresh actors never used in training,
  tuning, or selection; frozen configuration; pre-registered size
  justified by the interval width the claim needs (at 902 clips the
  clip-level CI is already ±2.8pt, wider after actor clustering —
  certifying ≥80% needs an interval that excludes the boundary, not
  a point estimate above it). Licence-clean for the claim being
  made. One claim per T1 set; consumed sets demote to val\*.
- **T2 — natural.** Spontaneous, in-situ expression with consent,
  labelled by self-report and/or independent annotation, used to
  measure the acted→natural gap and to train/calibrate where
  licences and consent allow. Collection respects the privacy
  contract: on-device processing by default, no upload without
  explicit consent protocol. T2 is for validity, not certification:
  its labels are noisier and its distribution uncontrolled.
- **T3 — sensory / live-stream.** Timed live sessions on device,
  enrolled and unenrolled states separated, backend and fps logged.
  T3 measures what the user perceives; it is where "accuracy and
  sensory quality disagree" becomes a number instead of an
  impression.

### Five-number report (T3, and T1/T2 where applicable)

Every live or certification report carries five numbers, not one:

1. **Accuracy** — with data layer, n, split, and CI.
2. **NEUTRAL false alarms per minute** — non-NEUTRAL predictions
   during labelled NEUTRAL/quiet time, per minute. The live-bias
   failure mode (NEUTRAL ≈ 0) is invisible in clip accuracy and
   obvious here.
3. **Label switch rate** — displayed-label changes per minute at the
   shipped decision stride and smoothing; perceived flicker.
4. **Time-to-correct** — from expression onset (labelled) to the
   first sustained correct label; latency-to-accuracy in live form.
5. **ECE** — expected calibration error of the reported confidence,
   so a 0.9 the user sees means 0.9.

A change that improves accuracy while worsening false alarms,
switch rate, or ECE is a Pareto trade to be reviewed at pair close,
not an improvement to be announced.

## Licence-tier gate (Kiji, 2026-12-26)

Mimic's own output ships under **MIT** (relicensed 2026-12-26;
earlier Apache 2.0 versions keep their irrevocable grant). Data,
models and dependencies are tiered in
[license-policy.md](license-policy.md) and
[data-protocol.md](data-protocol.md):

- **Tier A** (permissive + attribution) may train shipped weights.
- **Tier B** (NC / SA / research-only) is **test-only**: certification,
  evaluation and research reference; never trains shipped weights,
  derived data never enters the repo, aggregate metrics only.
- Unverified licence: not downloaded, not used, not registered as a
  candidate until the licence text is read on an official record.

Registry consequence: every candidate experiment row states the tier
of its training data and of any pretrained component it depends on.
A row whose training path touches Tier B may still run as research,
but its verdict can never be "adopted for shipping" — adoption for
shipping requires a Tier A retrain, registered as its own row with
its own prediction. Certification (T1) may use Tier B corpora as
test data; that does not contaminate the shipped artifact, because
nothing is fit to them (anti-Goodhart rule 1 already forbids fitting
to T1).

## Relation to the existing loop and pair rules

Nothing here overturns `ai-research.md` or `research-plan.md`. The
increments are exactly:

- decomposition is made explicit (`Solve(P)` leaves carry verifier +
  kill criterion) where the loop previously said "diagnose,
  hypothesize ≥3 families, matrix cells";
- hypotheses carry **registered quantitative predictions** and the
  loop scores them, where previously cells were ordered
  cheapest-first qualitatively — cheapest-first remains the tiebreak
  and the within-family order;
- prediction error becomes a recorded object that updates family
  priors (strategy recursion), where previously negatives were
  archived with mechanisms but forecasts were never audited;
- the sample is split into T1/T2/T3 with a five-number report,
  where previously "validation" was one consumed actor set and live
  quality was unmeasured;
- anti-Goodhart rules 1–3 make explicit what dual numbers, val\*
  demotion, and the live-bias post-mortem already implied.

The loop steps, ≥3 hypothesis families, Pareto gate, archive of
negatives, two-loops-<1pt escalation, fusion three numbers,
actor-disjoint splits, corpus roles, and the pair-completion rule
all stand as written. Corpus-role note: RAVDESS remains local
evaluation only; only aggregate metrics enter this repo, never
derived data.
