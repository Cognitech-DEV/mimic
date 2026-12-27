# Research direction (revised 2026-12-26)

This document supersedes the Android-first direction in
[architecture.md](architecture.md), [engineering-plan.md](engineering-plan.md)
and [research-plan.md](research-plan.md). Those documents remain as the
record of phase 1; where they conflict with this document, this document
governs.

## Decision (Kiji, 2026-12-26)

1. **Android is frozen.** No new app work, no delegate/fps work, no
   live-parity work. The existing app stays in the repo as the phase-1
   artifact. Android re-enters only as deployment of a representation
   that has already won offline (Phase 5 gate below).
2. **The target changes from product to representation.** Mimic is now
   a research project on one question (below). Emotion classification
   is the validation task, not the product.
3. **Offline compute is unrestricted by phone limits.** The full GNM
   Prediction stack (GLR `vit_large`, GMR, JAX Fitter) is in scope.
   Heavy batch work runs on Colab; cheap arms run on pop-os.

## Why: what phase 1 got wrong

GNM Head is a parametric 3D generative prior (identity 253, regional
expression PCA 383, 4-joint rig), built for animation, rendering,
reconstruction and spatial conditioning of generative models. It does
not see a camera. Camera perception is the separate GNM Prediction
chain: GLR landmarks → GMR feed-forward identity/expression/pose →
Fitter (parameter priors, anatomical/collision constraints, temporal
smoothness, one shared identity across a video) → OpenXR Mapper
(383 PCA → 68 named semantic blendshapes).

Phase 1 kept only GLR `edge_xxs`, dropped GMR/Fitter/OpenXR Mapper for
size reasons, and substituted a home-grown ALS inversion with identity
fixed at the mean and a 2D similarity transform instead of pose. That
measured "edge landmarks + mean-identity ridge inversion", not GNM.
Four specific errors:

- **Disentanglement disabled.** Identity was never estimated, so
  expression coefficients absorb per-person morphology and pose.
  "Identity is never exposed" (privacy, kept) was conflated with
  "identity is never estimated" (wrong). Enrollment calibration was a
  patch over this hole: population 62.6% vs enrolled 74.2%, NEUTRAL
  false alarms 25.6/min, cross-corpus collapse 77.5% → 40.6%.
- **PCA coefficients treated as semantic features.** Google states raw
  PCA coefficients lack direct semantic interpretability; that is why
  the Semantic Sampler and OpenXR Mapper exist. The 383 dims are
  regional PCA (left eye 100, right eye 100, lower face 150, tongue
  32, iris 1) retaining deformation variance, which is dominated by
  jaw/viseme/speech articulation, not affect. Variance is not
  discriminative information. Window statistics over ~350 dims/frame
  on a few thousand acted clips invite actor/corpus-style learning.
- **Semantic bridges excluded.** The OpenXR Mapper (~2.7 MB) is the
  lightweight, real-time semantic layer; MediaPipe 52 vs OpenXR 68 is
  the like-for-like comparison, not 52 vs 383 PCA. The Semantic
  Sampler (20 action-driven expression classes, dual CVAE) is a
  generative prior we never used, while fighting sample scarcity by
  collecting acted data.
- **Deployment inverted.** Only GLR edge and the OpenXR Mapper are
  on-device components; GMR (~1.9 GB), GLR `vit_large` (~1.6 GB) and
  the Fitter are offline. Phase 1 forced heavy perception onto the
  phone and discarded the light semantic layer.

Phase-1 numbers remain valid as measurements of that pipeline and as
the baseline arm. They are not evidence about GNM used as designed.

## Research question

> Does GNM's disentangled generative prior — fitted with shared
> identity and pose, read out through its semantic layer — produce an
> expression representation that is identity-invariant and generalises
> across people and corpora better than compact blendshapes, on
> emotion as the validation task?

Sub-questions, in dependency order:

1. **Semantic readout.** Does 383 PCA → OpenXR 68 beat raw PCA and
   MediaPipe 52 under identical protocol, population (no enrollment)
   first?
2. **Identity separation.** Does estimating a shared per-person
   identity (solver-internal, never exposed) remove morphology from
   expression coefficients, measured directly by an identity probe?
3. **Official pipeline as teacher.** Does GLR `vit_large` + GMR +
   Fitter (video preset: shared identity, temporal smoothing) beat
   every edge arm on population and cross-corpus numbers? If the
   official pipeline does not win, GNM-for-emotion is falsified and
   the project stops or pivots; no amount of classifier work rescues
   it.
4. **Generative prior.** Does the Semantic Sampler help — synthetic
   coefficient augmentation, prior-regularised fitting, prototype /
   likelihood readout — on population cross-corpus metrics, not dev?
5. **Trajectory.** In semantic space, does neutral-relative trajectory
   dynamics (onset/apex/offset, derivatives) beat window statistics,
   and do sensory metrics (false alarms/min, switches/min, ECE)
   improve with it?

## Arms under identical protocol

Every phase compares arms on the same clips, splits and classifier
budget. Face-only / audio-only / fused reported every time; audio
features and fusion weight stay frozen at the phase-1 rich-functional
configuration so face representation is the only moving part.

| Arm | Representation | Where it runs |
|---|---|---|
| B0 | MediaPipe 52 blendshapes | pop-os (cached) |
| B1 | Phase-1 ALS 383 PCA (mean identity) | pop-os (cached) |
| A | B1 → OpenXR Mapper 68 | pop-os |
| B | Shared-identity solver v2 → PCA and → OpenXR 68 | pop-os |
| T | Official pipeline: GLR vit_large + GMR + Fitter → PCA / OpenXR 68 / gaze+pose | Colab |
| G | T or B + Semantic Sampler augmentation / prior | Colab / pop-os |

## Metrics and targets (revised)

Primary, in order:

1. **Population accuracy** (no enrollment), actor-disjoint, face-only
   and fused. Enrollment is a secondary condition; a representation
   that needs enrollment to work has not separated identity.
2. **Cross-corpus gap** ≤ 15 pt, as before. Dev-only numbers never
   adopt a configuration.
3. **Identity probe**: actor-ID classification from expression
   features. Chance is the target; lower is better disentanglement.
   Reported beside emotion accuracy for every arm — the trade-off is
   the result.
4. **Sensory metrics** retained from phase 1: NEUTRAL false
   alarms/min, label switches/min, ECE, time-to-correct.
5. Fit quality where applicable: landmark reprojection error,
   coefficient distribution vs the GMR/Fitter reference distribution.

The phase-1 dual target (dev ≥ 80% and gap ≤ 15 pt) is demoted to a
stretch goal. Representation gates come first; chasing 80 on a
representation that leaks identity is what phase 1 did.

## Phases and gates

### Phase 1 — Representation audit (pop-os, cached coefficients)

- A: existing CREMA-D/RAVDESS solved coefficients → OpenXR Mapper →
  68 dims, same protocol vs B0/B1, population and enrolled.
  Caveat recorded in advance: the mapper expects GMR/Fitter-distributed
  coefficients; ALS coefficients are ridge-shrunk with mean identity,
  so A failing may indict the solver, not the semantic layer. That is
  what B and T disambiguate.
- B: solver v2 — clip-level shared identity (head subset only, with
  priors; teeth/eye identity unobservable from 2D and stays fixed),
  full pose in place of 2D similarity, per-frame expression.
  Identity estimated from neutral/enrollment frames where available,
  frozen for the clip; never exposed outside the solver.
- Region/truncation ablation: eye-only, lower-face-only, top-k per
  region (the mapper itself truncates eyes to 50+50).
- Identity probe on B0/B1/A/B.

Gate: if A or B beats B1 on population accuracy and identity probe,
the semantic/identity hypothesis is alive and Phase 2 is justified.
If neither moves population numbers, skip to Phase 2 anyway — only
the official pipeline can falsify GNM itself; A/B can only falsify
our solver.

### Phase 2 — Official pipeline teacher (Colab)

- Run GLR `vit_large` + GMR + Fitter (video preset) + OpenXR Mapper
  on CREMA-D and RAVDESS subsets, expanding to full corpora only
  after a throughput smoke test (below).
- Compare T arms (PCA 383, OpenXR 68, +gaze/pose) against B0/B1/A/B
  under identical protocol, including identity probe and
  cross-corpus.
- This phase is the falsification test for the whole direction.

Gate: T must beat B0 on population face-only and cross-corpus gap to
continue. If it does not, stop GNM-for-emotion, publish the negative
result with the phase-1 record, and re-decide the project. No
classifier, data-collection or engineering workarounds past this gate.

### Phase 3 — Generative prior (Colab / pop-os)

Only if Phase 2 passes.

- Coefficient-space synthetic augmentation from the Semantic Sampler
  (label → expression samples + solver-noise model matched to
  measured coefficient error), identity augmentation by construction.
- Prior-regularised fitting: sampler/coefficient-distribution prior
  inside solver v2 / Fitter configuration.
- Prototype and likelihood readout in semantic space vs trained
  classifier.
- Render-and-re-extract augmentation (analysis-by-synthesis) only if
  coefficient-space augmentation shows signal; it is the expensive arm.

Gate: augmentation must improve population cross-corpus numbers, not
dev. Synthetic data that only helps in-corpus is corpus-style learning
with extra steps.

### Phase 4 — Trajectory and fusion

Only if Phase 2 passes.

- Neutral-relative trajectories in OpenXR 68 space; onset/apex/offset
  and derivative features vs window statistics; Fitter temporal
  smoothing as a factor, not an assumption.
- Audio fusion re-opened only after the face representation is frozen.
- Sensory metrics as first-class outcomes.

### Phase 5 — Distillation and deployment (Android re-entry)

Only if Phases 2–4 produce a representation that beats B0 population
and cross-corpus.

- Distill the teacher into an edge student: GLR edge + enrollment-time
  shared-identity fit + OpenXR Mapper, or a direct semantic regressor
  trained on teacher outputs.
- Android work resumes here, with the phase-1 fps/thermal gates
  applied to the student, not to GNM itself.
- T2 live collection is re-decided here, against the frozen
  representation, as certification data — not before.

## Compute plan

- **pop-os is the default** (14 cores / 30 GB / no GPU, CI runner
  first, zero marginal cost): all CPU batch work — harness,
  cached-corpus/cached-coefficient arms, probes, long runs as
  low-priority shards yielding to CI load. Phase 1 ran here.
- **Colab buys GPU only** (Kiji's personal Google AI Pro / Colab Pro
  entitlement; the Cognitech Workspace account has none; balance
  ~172 CU at 2026-12-27, A100 9.59–13.1 CU/h by variant). Only
  workloads verified on GPU run there: a probe must prove GPU
  delegation before scaling, and CPU-fallback full runs are
  forbidden — the 2026-12-27 smoke showed the full GNM stack on
  12 CPU threads under an A100 allocation, which is pop-os work at
  A100 prices. Each run states its CU budget first
  (s/clip × clips × rate), passes a clip-0 gate before scale-up,
  always disconnects at the end, and reports CU balance
  before/after. CU is reserved for falsification-gate-level
  experiments.
- **Universal cost gate**: estimate total cost before any batch
  run; over budget means redesign first (downsample / subset /
  change arm), never solve an order-of-magnitude problem by
  switching machines. Phase 2 teacher at the measured 518 s/clip
  runs full-corpus on neither host until per-clip cost drops
  (see results/DECISIONS.md 2026-12-27 cost gate).
- Corpora are downloaded **inside** Colab from their original sources
  (CREMA-D, RAVDESS), never uploaded from local copies: cleaner
  provenance, no licence-grey transfer, no personal data involved.
  Only derived coefficients and aggregate metrics come back.
- Before any full-corpus run: a smoke run measuring wall-time and
  compute units per clip, extrapolated to corpus scale and reported
  to Kiji. Full runs are sized from that measurement, not assumed.
- Notebooks are committed to the repo (`harness/colab/`) with pinned
  package/model versions so a run is reproducible outside Colab;
  Colab is a compute backend, not the record.

## Frozen until their phase gate

- Android app, GPU/NNAPI delegate, live parity, debug-log work.
- RSI classifier loops on phase-1 features.
- T2 live collection and its five open decisions.
- Audio feature work and fusion-weight tuning.
- Sample-expansion corpus downloads beyond what Phase 2 needs.

## What stays from phase 1

- Evaluation discipline: actor-disjoint splits, calibration/validation
  separation, consumed-set labelling, face/audio/fused triple
  reporting, negative results archived.
- Sensory metrics and the five-number reporting format.
- Licence policy (code MIT, weights inherit upstream) and the
  weights+model-card publishing rule.
- Identity coefficients never leave the solver; emotion output is a
  probabilistic estimate, never a claim about inner state.
- The app and its measurements, as the phase-1 artifact and B1 arm.
