# Mimic: dense-landmark expression representation and audio-visual emotion estimation

> **Direction revised 2026-12-26.** Phase 1 (below) ran GNM as an
> edge landmark backend with mean-identity coefficient inversion on a
> phone. That measured our solver, not GNM as designed: the full
> Prediction chain (GLR -> GMR -> Fitter with shared identity ->
> OpenXR semantic readout) was excluded. Android is now frozen and
> the project is a representation research programme with offline
> compute; see [docs/research-direction.md](docs/research-direction.md).
> Phase-1 results below stand as measurements of that pipeline and as
> the baseline arm.

Mimic is an experimental system for estimating acted emotion categories
from a face stream and a speech stream, running on a phone. It is built
around one research question and one systems question:

1. **Representation.** Does a dense geometric face representation —
   729 landmarks fitted to a parametric expression model — carry emotion
   signal that a compact blendshape representation (52 coefficients)
   misses, and does that advantage survive actor-disjoint and
   cross-corpus evaluation?
2. **Deployment parity.** Can the offline measurement protocol be
   reproduced in a streaming on-device pipeline (trailing windows,
   enrollment calibration, delegate-bound inference) without the
   feature distribution shifting out from under the classifier?

There is no avatar and no identity reconstruction. The parametric model
(GNM, Google's Generative aNthropometric Model) is used strictly as an
expression parameter space; identity coefficients never leave the solver.

Companion documents: [ENGINEERING.md](ENGINEERING.md) (implementation
and on-device measurements), [docs/ai-research.md](docs/ai-research.md)
(experiment process), [`results/`](results/) (per-experiment evidence:
plot, data, verdict), [`results/DECISIONS.md`](results/DECISIONS.md)
(decision log).

## Results at a glance

Six classes (ANGRY, DISGUST, FEAR, HAPPY, NEUTRAL, SAD), face + audio
late fusion, actor-disjoint splits throughout. All figures are
acted-corpus measurements, i.e. relative baselines under controlled
elicitation, not estimates of accuracy on spontaneous behaviour.

| Configuration | Dev | Held-out validation | Gap |
|---|---|---|---|
| GNM expression path, fused | 78.3% | **76.1%** | −2.2 pt |
| Blendshape path, fused | 78.0% | 74.3% | −3.7 pt |
| GNM + temporal dynamics + rich audio functionals, fused | 83.6% | 80.6%* | — |

Protocol for the first two rows: CREMA-D train actors 1001–1080
(6,540 clips), validation actors 1081–1091 (902 clips) frozen before
evaluation, no parameter tuned on validation, fusion weight w = 0.5
fixed in advance; dev is 5-fold actor-grouped cross-validation inside
the train pool. \*The third row reuses the same validation actors after
they were reported on, so 80.6% is a consumed-set check (val\*), not a
zero-tuning result; certifying ≥80% requires actors no experiment has
touched. Per-class and per-modality breakdowns:
[`results/phase2-pair1/`](results/phase2-pair1/),
[`results/phase2-pair2/`](results/phase2-pair2/).

![Cumulative experiment evolution](results/experiment-matrix/experiment_evolution.png)

## Problem definition

Input: a front-camera frame stream (nominally 30 fps) and a 16 kHz
microphone stream, unsynchronized at the hardware level. Output: a
probability distribution over six emotion categories with valence,
arousal, and confidence readouts, updated on a 250 ms decision stride,
plus the intermediate representations (landmarks, expression
coefficients, derived geometric signals) exposed as timestamped
measurements for downstream modules.

Constraints that shape the design:

- **Actor generalization, not clip memorization.** Every split is
  actor-disjoint; feature selection and calibration statistics are
  computed inside the training fold. Random clip splits leak identity
  and were never used.
- **Cross-corpus transfer is measured, not assumed.** A configuration
  is only adopted with both a dev number and a held-out number from
  actors (and, in phase 1, a corpus) excluded from tuning.
- **Per-person neutral variation is a nuisance variable** to be
  normalized out by enrollment calibration, not signal.
- **Latency is part of the result.** Accuracy is reported together
  with frame rate, per-frame cost, and decision latency; a
  configuration that cannot run at interactive rates on the target
  device is a negative result regardless of accuracy.
- **Probabilistic output.** Emotion estimates carry confidence and
  modality-reliability state; the system degrades to face-only when
  speech is absent rather than fusing silence.

## Method

### Perception layer (L1) and derived signals (L2)

Two face backends sit behind one interface, so every downstream
experiment can swap the representation without changing the protocol:

- **MediaPipe Face Landmarker** — 478 landmarks (including 10 iris
  points) and 52 blendshape coefficients per frame. Default backend:
  28.5 ms/frame on host CPU, ~25–30 fps measured on a Galaxy Z Fold8.
- **GNM GLR `edge_xxs`** — 729 dense landmarks (663 face + 66 tongue;
  orbital 120, lips 93, iris ring 16, teeth 22) with a per-point
  variance estimate, from a 448×448 input. Optional backend; see
  *Speed* below.

The audio front end is 16 kHz capture with energy VAD (adaptive noise
floor), autocorrelation F0, spectral centroid, and MFCC 1–12 computed
per frame in pure Kotlin, unit-tested against the harness estimator.

L2 derived signals — canonical (Procrustes-normalized) coordinates,
head pose, gaze vectors, action-unit approximations, Delaunay strain
field, Voronoi cells clipped to the face boundary, contour level sets,
bilateral symmetry field, prosody contours — are computed from either
backend under backend-independent semantics and are available to
applications alongside raw L1 measurements; L2 is additive, never a
mandatory gateway. Catalog and implementation status:
[docs/api-layers.md](docs/api-layers.md).

![L1/L2 layer visualization, CREMA-D peak frames](results/layer-viz-cremad/overview.png)

### Timing and synchronization

Every L1/L2 signal carries `SignalTiming`: capture interval
(start/end, monotonic clock), production time, sequence number, and
clock domain. Camera timestamps use the sensor timestamp plus exposure
midpoint; audio timestamps map `AudioRecord.getTimestamp()` frame
positions onto the same elapsed-realtime base with drift estimation.
Cross-stream offset is measured with uncertainty, never assumed zero.
Frame-level association is nearest-neighbour with a tolerance;
interpolation is restricted to low-dimensional continuous signals and
flagged; windowed fusion bins by capture time, and late samples enter
the next stride. Each fused result carries an `AlignmentReport`
(skew, jitter, dropped-sample estimate); skew beyond tolerance
degrades confidence and can drop a modality. Design:
[docs/engineering-design-l2-sync.md](docs/engineering-design-l2-sync.md).

### Expression solver: landmarks → coefficients

GLR landmarks are fitted to the GNM shape model by alternating least
squares:

- unknowns are a 2D similarity transform (scale, rotation,
  translation) and the expression coefficients;
- 350 of 383 expression dimensions are free; tongue (32) and iris (1)
  dimensions are unobservable from the landmark set and locked;
- the coefficient step is ridge-regularized least squares, weighted
  per landmark by the inverse GLR variance, with the Gram matrix and
  its Cholesky factorization precomputed once (the basis is fixed, so
  per-frame cost is back-substitution plus the transform update);
- identity (253 dims) is fixed at the mean and never estimated;
- warm starting from the previous frame's coefficients reduces the
  iteration count (cold 4 → warm 2 in the on-device port).

Measured fit quality: mean reprojection error 10.7 px on RAVDESS
(p95 19.8 px) and 5.7 px on CREMA-D at 448 px input; warm solve
≈3.4 ms/frame on host CPU, an order of magnitude below GLR inference.
The residual is structured, not noise: it absorbs per-person identity
deviation from the mean template, weak-perspective approximation of
head pose, and ridge shrinkage. Downstream, the representation is
what matters — in the first controlled comparison (480 clips × 3
frames, leave-one-actor-out), expression mean+peak features reached
61.0% face-only accuracy (200 dims) against 51.5% for blendshapes,
and FEAR recall was 28/64 against 1/64: the dense representation
carries fear signal (brow/eye-region deformation) that 52 blendshapes
largely miss. Identifiability limits are real — some expression and
identity directions are near-collinear under 2D projection and ridge
spreads energy between them — which is why solver v2 (per-person
identity + full pose) remains an open experiment rather than a claim.
Detail: [`results/glr-solver/`](results/glr-solver/).

![GLR expression solver](results/glr-solver/glr_solver.png)

### Features, calibration, fusion

- **Face features.** Window statistics over the coefficient (or
  blendshape) sequence: mean and peak magnitude per dimension over a
  trailing 3 s window in the streaming system; whole-clip mean+peak
  in the offline protocol. Phase-2 pair 2 appended temporal-dynamics
  blocks (std, mean |velocity|, mean |acceleration|, phase-thirds
  differences, per-dimension peak timing) — see *Ablations*.
- **Audio features.** Speech emotion recognition, not transcription:
  prosody (F0, energy, rate, voice quality) is arousal-informative and
  valence-weak, so the audio path is arousal-primary and
  valence-auxiliary. Base set: 33 functionals; rich set: 161
  eGeMAPS-style functionals (F0/RMS/spectral sequences, MFCC+Δ,
  jitter/shimmer proxies, pause statistics).
- **Calibration.** Per-actor neutral enrollment: face features are
  expressed relative to the actor's neutral baseline (percentile-based,
  per-feature convergence), audio features are neutral-normalized per
  speaker (A2). Calibration is not optional decoration — it is worth
  +5.4 pt dev / +13 pt held-out on the rich audio set, and gradient
  boosting without it collapses (raw 53.1% → calibrated 66.7% in the
  phase-1 comparison), while logistic regression is mildly hurt by it.
  Classifier and calibration are therefore selected together.
- **Fusion.** Reliability-modulated log-linear pooling of face and
  audio posteriors, weight w = 0.5 frozen for headline numbers
  (dev-OOF optimum 0.45, marginal). Every experiment reports
  face-only, audio-only, and fused; a face-only number alone is
  treated as incomplete. Speech gating: no audio estimate unless the
  last voiced frame is ≤1.2 s old with sufficient voiced ratio,
  otherwise face-only fusion.
- **Classifiers.** HistGradientBoosting (150 iterations, lr 0.08,
  15 leaves) over in-fold-selected features (top-200 by variance in
  pair 1; top-k by one-way ANOVA F in pair 2, worth ≈+2 pt fused dev
  by itself) for face paths; logistic regression (C = 0.5) for audio.
  XGBoost and LightGBM cells were run under identical features:
  LightGBM ≥ HGB ≥ XGBoost on held-out actors by ~1 pt (≈9 clips,
  multiple-comparison territory); model family is second-order
  relative to data scale and calibration.

Window geometry was swept explicitly (trailing windows 0.5–4 s,
leave-one-actor-out): face accuracy rises 52.9% → 61.7% from 0.5 s to
4 s (mean+peak), audio 28.1% → 44.0%; best late fusion was face 3 s ×
audio 4 s voiced at 68.8% under that protocol. With incremental
rolling statistics, window length costs decision latency, not compute;
naive per-stride recomputation is prohibited by design.

![Window and fusion sweep](results/window-fusion/window_experiments.png)

## Data and evaluation protocol

- **CREMA-D** (Cao et al. 2014): 91 actors, 7,442 clips, six emotion
  labels with per-modality crowd ratings. Phase 2 trains on actors
  1001–1080 and validates on frozen actors 1081–1091. One train clip
  has no detectable face and is dropped from the blendshape path only.
- **RAVDESS** (Livingstone & Russo 2018): 24 actors, seven labels
  (adds SURPRISE). Used in phase 1 for development (8 actors, 480
  clips, leave-one-actor-out) and retained as a local cross-corpus
  reference; its data-use terms restrict it to local evaluation, so
  only aggregate metrics appear here.
- **Splits** are actor-disjoint everywhere (LOAO or grouped folds);
  feature selection, calibration statistics, and fusion weights are
  fit inside training folds. Validation actor sets are consumed per
  round: once reported on, they are never reused for tuning, and
  later numbers on the same actors are labelled val\*.
- **Reporting.** Dev and held-out numbers together, per-class recall,
  modality-wise numbers, sample sizes, and the dev definition (which
  changed between phases and is stated each time). Acted numbers are
  relative baselines; no spontaneous-speech claim is made anywhere.

## Results

### Cross-corpus transfer: the binding constraint was the gap

Phase 1 optimized within RAVDESS and reached dev 80.6%. Frozen
evaluation of that configuration family on held-out CREMA-D actors
gave 39.0% (gap −41.6 pt); the earlier GNM full-window configuration
fell 77.5% → 40.6%, with fusion actively harmful because the audio
path collapsed to 23.3% (near chance) on the new corpus. Stratified
diagnosis showed prediction collapse, not label noise: audio
predictions concentrated in FEAR+SAD (89%), face predictions in
NEUTRAL (58%) — an amplitude/normalization shift. Feature-level
domain-robustness fixes (per-actor scaling, direction-only features,
intensity augmentation, per-speaker audio normalization) bought
+5.1 pt held-out but left the gap at −41.6 pt. Conclusion: at this
data scale, in-domain training data is the lever; feature engineering
cannot substitute for it. Multi-corpus training then closed the gap
to −5.1 pt (validation 69.1%), and full CREMA-D training (80 actors)
reached 76.1% with gap −2.2 pt. The blendshape path transfers better
at small scale (−17 pt vs −37 pt cross-corpus) and converges with the
GNM path at full scale (face validation 68.3% vs 67.4%); the GNM
path's fused advantage (+1.8 pt) comes from complementarity with
audio, not face accuracy alone.

![Cross-corpus validation](results/cross-corpus/cremad_validation.png)

### Per-class behaviour

FEAR is the binding class on every modality and at every scale:
fused recall 49.4% (GNM) / 51.3% (blendshape) on frozen validation
actors, audio-only 29.2%. NEUTRAL and SAD are strongest (86–88%).
Phase features are the FEAR lever in dev (recall 60.6% → 65.6%) but
barely move held-out FEAR (53.9% → 53.9–55.8%): the validation
actors' fear expression is harder than the train pool's, and dev FEAR
gains must not be quoted as expected field gains. A FEAR log-bias
knob improves dev further and is explicitly not adopted without a
fresh-actor check.

### Ablations (phase-2 pair 2, dev = actor-grouped CV)

| Configuration | Face dev | Audio dev | Fused dev | Fused val\* |
|---|---|---|---|---|
| Baseline (mean+peak, base audio) | 70.6% | 56.4% | 80.3% | 78.5% |
| Rich audio functionals only | 70.6% | 64.4% | 83.2% | 79.7% |
| Face temporal dynamics only | 74.5% | 56.4% | 81.2% | 79.2% |
| Both | 74.5% | 64.4% | **83.6%** | **80.6%** |

Dynamics blocks were selection noise at n = 480 (3,447-dim full
dynamics collapsed to 31.9% face accuracy) and become signal at
6,540 clips (+3.8 pt dev), provided the feature budget grows with
them (top-400; the budget alone is worth +0.1 pt). Dynamics alone are
weak (58.1%): complement, not replacement. Rich audio functionals are
the single largest remaining lever (+8.0 pt audio dev), and audio
remains the weakest modality (dev 64.4% vs face 74.5%).

![Phase-2 pair 2 evolution](results/phase2-pair2/experiment_evolution_phase2_pair2.png)

### Speed and quantization

- **GLR precision.** Weight-only flatbuffer surgery (constant fp32
  weights rewritten, dequantize ops inserted) gives fp16 at 16.8 MB
  (from 33.4 MB) with 0.03 px mean / 0.10 px p95 landmark deviation —
  adopted. Per-channel symmetric int8 (8.9 MB) deviates 1.26 px mean,
  p95 3.78 px, max 19.3 px — rejected; that deviation would also
  swamp micro-expression-scale signals. fp8 has no LiteRT Android
  runtime path and is simulation-only. CPU latency is unchanged by
  weight-only quantization (dequantize + fp32 compute); XNNPACK gives
  ~4× median latency on desktop ratios.
- **On device** (Galaxy Z Fold8, debug-log sessions): MediaPipe
  ~25–30 fps; GNM GLR CPU-XNNPACK 7.8–8.5 fps, below the ≥10 fps
  sustained gate for a default backend, so GLR remains optional.
  GPU delegate creation is attempted directly (an earlier
  compatibility-allowlist pre-check rejected the device without
  trying); GPU/NNAPI sustained verdicts await benchmark logs.
- **Input downscaling is not deployable.** GLR's learned pooling
  tokenizer breaks under plain resize; flatbuffer surgery at 320 px
  runs at 0.68× latency but deviates 10.3 px in landmarks and 41% RMS
  in coefficients. A natively trained 320 px model would be expected
  at ~1.46× throughput by information-loss proxy — an estimate, not a
  measurement.
- **Heterogeneous scheduling simulation** (relative numbers,
  CPU-only = 1.0): GLR delegate speedup is the only large lever
  (~94% of frame cost); CPU parallelism is second-order (+4–18%);
  frame reuse at 0.5 roughly doubles throughput but its
  staleness/accuracy cost is unmodelled and gated on an experiment.
  Custom kernels are not supported by the model: the delegate already
  runs vendor-optimized kernels, and the NPU is reachable only through
  vendor delegates.

![GLR precision benchmark](results/glr-precision/glr_precision_benchmark.png)

![Heterogeneous architecture simulation (relative)](results/hetero-sim/hetero_sim.png)

### Streaming protocol parity

Offline accuracy does not transfer to the live pipeline by default.
The first on-device log showed FEAR/SAD monopoly with NEUTRAL ≈ 0.
Reproducing the live protocol in the harness factor-by-factor
(fused 18.8–21.0%, matching the device) isolated the causes, in
contribution order: (1) audio estimator/window mismatch — model
trained on whole-clip librosa features, fed a streaming estimator over
a blind trailing window including silence, where silence itself scored
≈0.99 DISGUST and fused at weight 0.5 (MFCC1 shifted −4.1σ);
(2) calibration-state mismatch — enrollment-trained model fed
population-default baselines, collapsing NEUTRAL first; (3) enrollment
subwindow length mismatched to live feature span; (4) GLR input
squashed to 448×448 instead of center-cropped (coefficient RMS
2.19×). Fixes: dual enrolled/population models selected by enrollment
state, audio model retrained on an exact port of the app estimator
over a speech-gated segment protocol, speech gate with face-only
fallback, center square crop. Protocol-simulated recovery: enrolled
fused 75.1% (GNM) / 73.4% (blendshape), unenrolled 63.1% / 66.3%,
NEUTRAL recall 87.9% enrolled. Live on-device accuracy itself remains
unmeasured. Detail: [`results/live-bias/`](results/live-bias/).

![Live protocol bias: reproduction and fix](results/live-bias/live_bias.png)

### System-level compass

End-to-end streaming simulation (cold start → steady state, modality
dropout) is the regression compass: accuracy 30.0% at 0.5 s →
71.6% at 3.5 s under partial-window conditions; face-only dropout
70.5%, audio-only 40.0%. Every change must move at least one compass
metric without regressing the others.

![System evaluation](results/system-eval/system_eval.png)

## Negative results

Kept with mechanisms so they are not re-tried blindly
([`results/DECISIONS.md`](results/DECISIONS.md)):

- **ROI tight crop** for GLR: 70.2% fused vs 75.4% center crop. GLR
  was trained on detector-box + 0.2-expansion ROI convention; a tight
  landmark-bounding-box crop removes forehead/chin context — input
  distribution shift, not solver failure (normalized reprojection
  error was unchanged).
- **Keyframe selection**: 50% frames → 75.2% fused, 25% → 73.5%,
  dominated on the Pareto frontier by the blendshape path.
- **Full dynamics at small n**: 3,447 dims at n = 480 → face 31.9%;
  feature selection picks noise. Reversed at 6,540 clips (above).
- **Shape-only / direction-only features**: 43.3% / 67.5% — amplitude
  carries class signal within a corpus even though it transfers badly.
- **Rule-based emotion mapping**: 33.5% LOAO; brow-down baseline ≈0.34
  even on neutral faces. Calibration mechanism transfers across
  actors; hand-tuned weights do not.
- **int8 GLR, GLR downscaling, custom kernels**: see *Speed*.
- **Micro-expression analysis**: recorded as exploration only.
  Gates before any claim: GLR device frame rate, 60/120 fps capture,
  landmark jitter noise floor; published lie-detection evidence is
  weak (~2% base rate) and no such claim is made.

## Limitations and open problems

- **Acted → spontaneous gap is unmeasured.** All accuracy figures are
  acted corpora under controlled elicitation. No spontaneous-speech
  validation set exists yet; field accuracy is unknown, not estimated.
- **≥80% is uncertified.** Dev OOF fused is 83.6% and consumed-set
  val\* 80.6%, but selection used the same dev (22 cells, winner's
  curse) and no untouched actors remain in CREMA-D. Certification
  needs a fresh-actor corpus.
- **FEAR** remains at ~50% fused recall on held-out actors; whether
  this is a representation limit, an elicitation artifact, or actor
  heterogeneity is unresolved.
- **Audio** is the weakest modality; a pretrained speech-emotion
  embedding (e.g. emotion2vec-class, ~90M parameters) is the obvious
  A/B but is deferred on size/latency grounds and has not been run.
- **Solver identifiability**: identity fixed at the mean, weak
  perspective, ridge shrinkage. Per-person identity fit + full pose
  (solver v2) may reduce structured residual; effect on downstream
  accuracy is unknown.
- **GLR frame rate** on device (7.8–8.5 fps CPU) is below the
  default-backend gate; GPU/NNAPI sustained numbers are pending. Thermal
  behaviour over minutes, not seconds, decides this.
- **Live accuracy** under real camera framing, microphone gain/AGC,
  and MediaPipe LIVE_STREAM smoothing (vs harness IMAGE mode) is
  unmeasured; protocol simulation is a proxy.
- **Lip reading** is an interface reservation, not a result. Gaze
  from GLR (iris-ring centroid) is implemented but directionally
  unvalidated; MediaPipe gaze signals are ready but uncalibrated.

## Reproduction

Research harness (Python; mediapipe, scikit-learn, librosa,
ai-edge-litert, flatbuffers). Scripts use paths relative to the script
location and run from `harness/`; corpora and derived fixtures are
local data, never committed — aggregate metrics land in `results/`.

```bash
cd harness
python phase2_pair1_eval.py     # frozen-validation headline table
python phase2_pair2_eval.py     # dynamics / rich-audio ablations
python glr_solver_eval.py       # solver reprojection + LOAO features
python window_experiments.py    # window geometry sweep
python validate_cross_corpus.py # frozen cross-corpus evaluation
python live_bias_eval.py        # live-protocol factor reproduction
python system_eval.py           # streaming compass
python hetero_sim.py            # relative scheduling simulation
```

Android app (JDK 17, Android SDK 35, Gradle ≥ 8.9):

```bash
gradle :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
```

Model files are fetched/generated at build time from upstream sources
at pinned SHA-256 (MediaPipe face landmarker, GLR fp32 → fp16 by
weight surgery, GNM solver basis subset, classifier parameters);
nothing model-shaped is stored in git. Experiment bookkeeping
(accuracy bounds, fusion-weight convexity, Pareto dominance) is
proved in Lean 4 in [`verification/`](verification/); empirical
numbers are measurements, and the proofs only guarantee the arithmetic
around them.

## Repository map

- `app/` — Android implementation (L1 backends, L2 signals, solver,
  emotion engine, UI, benchmark, debug log).
- `harness/` — offline extraction, evaluation, and simulation scripts.
- `results/` — per-experiment evidence and the decision log.
- `docs/` — layer catalog, timing/sync design, data protocol, AI
  research process, debug-log schema.
- `verification/` — Lean 4 bookkeeping proofs.
- [ENGINEERING.md](ENGINEERING.md) — implementation results and
  on-device measurements.

## License and data provenance

Mimic is an open-source research project with non-commercial
intent. Its own code and documentation are MIT (`LICENSE`; versions
before 2026-12-26 were Apache 2.0, irrevocable for those versions)
— note MIT itself permits commercial use of the code by others;
restrictions live in specific upstream-derived weights, not the
project. Third-party components keep their licences
(GNM/MediaPipe/LiteRT/AndroidX Apache 2.0; see
`THIRD_PARTY_NOTICES.md`). **Weights inherit their upstream
data/base licences** and are published with model cards in
[`weights/`](weights/README.md): every training run shares its
weights there, labelled per file (e.g. CREMA-D-trained weights are
ODbL/DbCL-encumbered, not MIT; Emozionalmente/EmoDB CC BY 4.0
training is attribution-only). Tier labels and the redistribution
check are defined in `docs/license-policy.md`. Raw data and derived
fixtures never enter this repo.

## References

- GNM / GLR: Google, *Generative aNthropometric Model*,
  https://github.com/google/GNM (shape model `google/gnm-v4`, landmark
  regressor `google/glr-v4`).
- MediaPipe Face Landmarker: Google MediaPipe Tasks (478 landmarks,
  52 blendshapes).
- CREMA-D: Cao, H. et al., "CREMA-D: Crowd-sourced Emotional
  Multimodal Actors Dataset", *IEEE Trans. Affective Computing*, 2014.
- RAVDESS: Livingstone, S. R. & Russo, F. A., "The Ryerson
  Audio-Visual Database of Emotional Speech and Song (RAVDESS)",
  *PLoS ONE*, 2018.
- eGeMAPS: Eyben, F. et al., "The Geneva Minimalistic Acoustic
  Parameter Set (GeMAPS) for Voice Research and Affective Computing",
  *IEEE Trans. Affective Computing*, 2016.
