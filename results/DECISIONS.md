# Process and decision log

Why each step was taken, what was decided, and what was concluded.
Written for later paper drafting; dates are decision dates.

## 2026-12-22 — Project framing

- Question: can Google GNM run as an Android app from the phone camera?
- Finding: GNM is a parametric 3D human model (identity 253-D,
  expression 383-D), not a camera tracker. The camera-facing part is
  GNM Prediction GLR (729 dense landmarks + uncertainty); the shape
  model itself never sees the camera.
- Decision: build an open-source Android app (Cognitech asset, Apache
  2.0, CI-built APK) instead of a one-off demo. Initial avatar framing
  was dropped the same day (see below).

## 2026-12-22 — No avatar; GNM as perception layer

- Correction by project owner: the goal was finer landmarks from the
  camera, not a rendered avatar.
- Decision: avatar rendering is an explicit non-goal. GNM's role is
  perception + expression representation. MediaPipe Face Landmarker
  (478 landmarks, 52 blendshapes, 3.76 MB, phone-real-time by design)
  is the current backend; GLR edge_xxs (~33 MB, phone fps unverified)
  is the candidate accuracy backend, benchmark-gated (>=10 fps
  sustained on mid-range, else keyframe-only or dropped).
- Minimal-stack decision: GLR edge_xxs only (not vit_large ~1.6 GB,
  not GMR ~1.9 GB, not cloud fitter); GNM shape used as expression
  parameter space only (no mesh/texture/teeth/tongue geometry);
  unobservable dimensions (tongue 32, iris 1) locked.

## 2026-12-22 — Multi-module apps; voice is SER, not STT

- Apps: (1) expression -> hidden-emotion recognition, (2) voice,
  (3) reserved interfaces. Voice was corrected from speech-to-text to
  speech emotion recognition: timbre/pitch/voice-quality features.
- Theory basis: arousal is carried by physically direct acoustic cues
  (F0, energy, rate) and is reliable from voice; valence depends on
  timbre/spectral detail (spectral balance, formant position,
  intensity variation) and is weak from audio alone. Face is the
  valence-strong modality, voice the arousal-strong one.
- Decision: dimensional weighted fusion (valence face 0.7/voice 0.3,
  arousal voice 0.65/face 0.35 initial), reliability-modulated,
  log-linear label pooling. Engineering route (eGeMAPS-style features)
  as base; pretrained model route (emotion2vec, +13 pt on IEMOCAP at
  ~90M params) as A/B upgrade. Voiceprint used only for per-speaker
  baseline normalization, never identification.

## 2026-12-22/23 — Evaluation harness before features

- Decision: closed-loop harness on public labeled AV data (RAVDESS,
  8 actors, 480 clips, filename = ground-truth emotion) before
  building more features. Labels are human ground truth; MediaPipe
  outputs measurements, not emotion — the emotion mapping is ours.
- License constraint: RAVDESS is CC BY-NC-SA; data and derived
  fixtures stay local, never committed or shipped. Trained-weight
  distributability under Apache 2.0 is unresolved and blocks shipping
  learned weights.
- Results (emotion-loao/): rule weights 33.5% raw, 35.8% with
  per-actor neutral calibration, 51.5% calibrated logistic regression
  LOAO. Calibration alone compresses toward NEUTRAL because the rule
  weights were written for the uncalibrated distribution — calibration
  and classifier must be designed together.
- FEAR/SAD are nearly invisible in face blendshapes (1/64, 9/64) but
  present in voice (31/64, 30/64); fusion reaches 70.0%. This
  validates the modality division of labor empirically.

## 2026-12-23 — Calibration and cold start

- Question: do baselines/weights from acted data generalize? Answer:
  the calibration mechanism transfers (per-person adaptive), tuned
  weights do not. Method: leave-one-actor-out validation, simple
  rounded weights, per-actor neutral baseline.
- Logic simulation found three defects in the first design:
  expressive-face deadlock (gate never opens), angry-resting-face
  permanent voice-only, sustained expression absorbed into baseline.
  Fixes: gate on voice arousal + feature stability, per-feature
  convergence, percentile (p10-p20) baseline, explicit-calibration
  fallback after 60 s. Supported by FACS practice (neutral baseline
  required before scoring) and SER speaker-normalization literature.
- Cold start: face reliability = visibility x calibration convergence;
  voice carries the estimate until the face baseline converges.

## 2026-12-23 — Window and fusion sweep

- Question: optimal sliding-window lengths and fusion scheme in the
  time dimension. Trailing-window LOAO simulation, windows 0.5-4 s.
- Conclusions (window-fusion/): face accuracy rises monotonically to
  3 s then flattens; short audio windows are nearly unusable (28% at
  0.5 s) and trailing windows include sentence-final silence, so
  runtime audio windows must be VAD-aligned to voiced segments. Best
  late fusion face 3 s x audio 4 s = 68.8%; matched 2 s = 64.8%
  latency tradeoff. Late fusion preferred over early concat (equal
  accuracy, modular, graceful single-modality degradation). Window
  length costs decision latency, not compute, if rolling statistics
  are incremental.

## 2026-12-23 — Perception-base architecture

- Decision: camera -> FacePerceptionSource and mic ->
  AudioPerceptionSource are the generic base; apps (1 emotion,
  2 lip reading, 3 future modules) consume base interfaces only.
  FaceLandmarker is MediaPipe, not GNM; GNM enters only as a second
  backend behind the same interface. Windowing/calibration/fusion are
  app policy. Lip reading adds a requirement: benchmark must include
  lip-region landmark accuracy and frame-rate stability.
- v0.4 implemented the audio base (16 kHz, VAD, F0/energy/centroid/
  MFCC) and windowed dual-modal emotion fusion in the app.

## 2026-12-23 — GLR precision (fp16/int8)

- Question: convert GLR to fp16/fp8/int8, runtime-switchable, and
  benchmark. Correction: fp8 has no LiteRT Android runtime path
  (simulation only). Official GLR release is a fp32 TFLite binary
  (SHA-verified), so standard PTQ converters cannot be used;
  weight-only flatbuffer surgery instead.
- Conclusions (glr-precision/): fp16 halves size (16.8 MB) with
  negligible landmark deviation (0.03 px mean) — usable now. Int8
  quarters size (8.9 MB) but deviation is material even per-channel
  (1.26 px mean) — needs activation calibration, QAT, or mixed
  precision. CPU latency unchanged (dequant + fp32 compute); real
  acceleration requires GPU fp16 delegate or quantized kernels,
  measured on device.

## 2026-12-23 — GPU toggle and no-device development

- Decision: GPU acceleration is a user setting, default OFF.
  Development/CI always run the CPU path; on a real device the user
  can enable GPU delegates (MediaPipe, GLR interpreter). Backend
  (MediaPipe/GLR) and GLR precision (fp32/fp16/int8) are likewise
  runtime switches for on-device benchmarking.
- GLR backend skeleton landed behind FacePerceptionSource with
  build-time SHA-pinned model fetch; expression fitting still open,
  so it emits landmarks + uncertainty only.

## 2026-12-23 — System evaluation harness as compass

- Decision: one end-to-end streaming evaluation (cold-start curve,
  per-class recall, modality dropout, latency budget) as the
  development compass; changes must move a compass metric without
  regressing others. First run exposed weak early seconds (30% at
  0.5 s) because classifiers train on full windows only — partial-
  window training is the queued fix.

## 2026-12-23 — Micro-expression layer (exploration only)

- Status: discussion recorded at Kiji's request; NOT a decision,
  commitment, or scheduled work. No roadmap entry until Kiji
  promotes it.
- Question: GLR gives 729 dense landmarks (+ uncertainty) and GNM
  a 383-dim expression space — is there theory support for a
  fine-grained micro-expression recognition layer?
- Theory: FACS decomposes facial movement into ~44 action units
  (AUs) with intensity grades and onset/apex/offset phases; emotion
  is a many-to-many AU pattern, not a deterministic code.
  Micro-expressions are typically <500 ms (strictly 40-200 ms),
  low-amplitude and localized. Computational MER splits into
  spotting (locate onset-offset in long video) and recognition;
  standard corpora CASME II and SAMM are 200 fps, FACS-coded, with
  onset/apex/offset labels; MEGC evaluates with UF1/UAR and
  cross-database protocols. Leakage/deception claims are weakly
  supported (Porter & ten Brinke 2008: true micro-expressions ~2%
  of coded expressions, present in honest and deceptive displays;
  Barrett et al. 2019: facial configurations are not reliable
  diagnostic indicators of emotion). Output would therefore be AU
  trajectories + emotion probability + uncertainty, never a
  deception claim — consistent with the existing estimate framing.
- Hard constraints: deciding factors are temporal resolution and
  noise floor, not parameter count. A 200 ms event is 6 frames at
  30 fps and invisible if GLR sustains only the 10 fps gate;
  60/120 fps capture plus matching inference throughput (or
  buffered non-realtime analysis) would be required. Measured
  precision matters: int8 landmark deviation (1.26 px mean) would
  swamp sub-pixel micro displacement; fp16 (0.03 px) is the only
  viable precision for this layer.
- Sketch (app layer above the perception base, alongside emotion
  and lip reading; no base-interface change): dense landmark
  displacement -> regional strain field (local compression/stretch,
  e.g. AU9 nose wrinkle, AU4 brow lowering) -> event spotting via
  change-point detection on AU-proxy energy -> AU intensity
  trajectories -> pattern features (duration, asymmetry,
  co-activation) -> emotion probability with abstention.
  Differentiators vs prior MER: 729-point strain instead of sparse
  landmarks/optical flow; per-landmark uncertainty for SNR gating;
  solver-based pose/identity separation for head-motion
  compensation, while keeping the fit-residual channel because
  fitting regularization may smooth away micro amplitude; existing
  per-person neutral-baseline calibration.
- Validation path if promoted: (1) static-face landmark jitter
  noise floor vs micro displacement amplitude; (2) synthetic
  injection of known amplitude/duration events via GNM parameter
  trajectories -> detection-limit surface; (3) CASME II/SAMM
  (license application required) leave-one-subject-out and
  cross-database UF1/UAR, with representation ablation as the core
  experiment: 52 blendshapes vs 729-landmark strain vs 383-dim
  expression parameters.

## 2026-12-23 — L1/L2/L3 layers, both L1 and L2 open

- Question: gaze can be estimated from MediaPipe (iris points +
  eyeLook channels) but only indirectly from GLR (iris ring indices
  291-298/647-654 measured from metadata x vertex groups; no pupil
  points, no head-pose output). Where does gaze live, and does
  emotion consume raw or derived signals?
- Decision: three layers. L1 perception base (raw measurements,
  backend-specific semantics), L2 derived signals
  (backend-independent semantics, one estimator per backend), L3
  apps. Both L1 and L2 are open; L2 is additive, never a mandatory
  gateway, because micro-expression needs raw displacement/fit
  residuals, lip reading needs lip landmark sequences, and research
  ablations need raw access. Emotion currently consumes L1 (52
  blendshape window features, experiment-validated); future mix
  (L2 AU primary, L1 residual, L2 gaze context) is decided by
  harness ablation, not architecture.
- Rules: L2 shares L1 timestamps/timeline; capability negotiation
  covers both layers (a 52-blendshape classifier does not transfer
  to 383-dim expression); derive once in L2 when two apps need a
  signal; L2 interfaces provisional until a second backend
  implementation validates them; encapsulation only if reused by
  >=2 apps, hides backend variance, and semantics are stable.
- Catalog: docs/api-layers.md inventories L1 as implemented
  (MediaPipe 478+52, GLR 729+uncertainty fp16-default, audio frames,
  timeline) and L2 prototypes with status: head pose, gaze, eye
  state/blink, action units, 383 expression coefficients + fit
  residual, region strain, mouth kinematics, voice prosody, voiced
  segments, signal quality, personal-baseline service, and the
  geometric/topological family (canonical landmarks, Delaunay
  strain, Voronoi cells, contour parameters, curvature, region
  metrics, symmetry field, motion field, trajectory spectrum, phase
  segmentation, AV synchrony). Voronoi is mask/visualization-grade;
  fixed-topology Delaunay strain is the feature-grade form. True
  iso-depth contours need solver mesh depth; MediaPipe z is
  pseudo-depth.
- Exclusions: identity coefficients (253) are solver-internal, never
  API (face-recognition template); pixel appearance/rPPG not exposed
  by the base; emotion estimates are L3 outputs; pupil diameter is
  unobservable on both backends; no deception claims.

## 2026-12-23 — GLR expression solver

- Solver: alternating similarity transform + ridge expression fit
  (350 free dims, tongue/iris locked, variance-weighted). First
  version had a y-axis sign error (model y-up vs image y-down);
  reprojection 84.7 -> 10.7 px after fix. Remaining error: identity
  unfitted, weak perspective, center crop vs ROI.
- Conclusion: fitted GNM expression beats blendshapes for emotion
  (61.0% vs 51.5% LOAO at 200 dims; FEAR 28/64 vs 1/64). The dense
  representation justification is empirical now, pending on-device
  fps. Solver v2: per-person identity + full pose.

## 2026-12-23 — Timing/synchronization model and L2 API decisions

- Problem found by audit: camera timestamps were analyzer-callback
  uptime (after bitmap conversion), audio timestamps were read-completion
  time for a frame covering the preceding 32 ms. Same nominal clock,
  different semantic points, tens-of-ms systematic offset. Acceptable
  for second-scale emotion windows, unusable for lip reading, AV
  synchrony, micro-expression.
- Decision: every L1/L2 signal carries SignalTiming (capture interval
  on a monotonic clock, production time, per-stream sequence, explicit
  clock domains; latency only within one domain). Camera capture from
  sensor timestamp, audio frame end from AudioRecord hardware timestamp
  mapped by frame position. Windowed L2 signals declare the input
  interval used; multi-input L2 emits an AlignmentReport with measured
  per-stream skew; skew beyond tolerance degrades confidence, alignment
  is never assumed. Aligned queries return sample + measured skew or
  nothing. SyncHealth (interval/jitter/dropped/latency) is observable.
  Implemented: base/SignalTiming.kt with unit tests incl. synthetic
  cross-stream offset detection; wired into MediaPipe/GLR/audio paths.
  Remaining: on-device camera/audio clock-offset calibration.
- Resolved with it: 383 coefficients are L2; L2 interface shape is
  hybrid (typed Source per family + common header + registry); events
  and streams share subscription with distinct payload contracts;
  calibration state held by L2 services; GLR variance formalized into
  a dedicated uncertainties field (z slot no longer borrowed);
  inference latency/fps exposed via SignalTiming/SyncHealth.

## 2026-12-23 — 80% target and experiment matrix

- Target set: >=80% fused LOAO accuracy, optimizing time and
  accuracy jointly, exploratory research mode. Current best 72.5%
  (GNM expression face + audio fusion w0.5). Input expansion comes
  from the L1/L2 catalog: temporal dynamics, head pose, gaze, AU
  phase, strain/symmetry, audio-visual sync.
- Negative result: per-actor neutral calibration hurts expression
  features (61.0 -> 59.4%) while identity is unfitted; revisit after
  solver v2. Matrix in results/experiment-matrix/.

## 2026-12-23 — Self-improving research rule

- Kiji set the rule: experiment group below target triggers the
  self-improvement loop (docs/research-plan.md), not repetition.
  Theory queue recorded (representation, temporal, fusion,
  calibration, quantization, evaluation validity, solver
  identifiability). L2 development continues in parallel.

## 2026-12-23 — Validation dataset: CREMA-D (held-out, license-clean)

- Kiji's direction: development research continues on RAVDESS;
  validation uses a completely different dataset — not only for
  licensing, but because cross-corpus generalization is the
  practically meaningful number.
- Primary validation corpus: CREMA-D (Cao et al. 2014). 7,442
  audio-visual clips, 91 actors (diverse age/race/ethnicity), 12
  sentences, 6 emotions (anger, disgust, fear, happy, neutral, sad),
  4 intensity levels, crowd ratings per modality (audio / visual /
  audio-visual) from 2,443 raters. License: Open Database License
  (ODbL 1.0) for the database, Database Contents License (DbCL 1.0)
  for individual clips — commercial use and redistribution allowed
  with attribution; a publicly used derived database must stay ODbL.
  Unlike RAVDESS (CC BY-NC-SA), derived fixtures/plots can enter the
  repository with attribution.
- Protocol: freeze model, features and thresholds on RAVDESS, then
  evaluate on CREMA-D without tuning on it. Report the cross-corpus
  gap, per-class recall, and a high-rater-agreement subset. If
  CREMA-D ever gets tuned on, it becomes a development corpus and a
  third corpus is needed for validation.
- Label mapping: 6-class subset (no calm, no surprise in CREMA-D);
  RAVDESS numbers must be recomputed on the same 6 classes for a
  fair gap figure.
- Secondary stress corpus (optional): eNTERFACE'05 — 42 subjects,
  14 nationalities, 6 emotions incl. surprise, no neutral, MIT-like
  license, older/lower-resolution recordings.
- Audio-only supplement (optional): JL-Corpus, CC0, 4 speakers —
  license-cleanest but too few speakers to validate generalization.
- Rejected on license: TESS (CC BY-NC), MEAD (non-commercial
  research terms), IEMOCAP/MSP-IMPROV/Aff-Wild2 (EULA-gated).

## 2026-12-23 — Cross-corpus first result: 61.6% -> 44.7%

- CREMA-D subset (actors 1001-1010, 807 clips) downloaded and
  extracted; frozen RAVDESS logreg on calibrated blendshape means:
  RAVDESS LOAO 61.6% vs CREMA-D 44.7% (face-agreement >=70 subset
  51.5%). Rule weights collapse to NEUTRAL cross-corpus (31.6%).
  NEUTRAL recall 0% under baseline subtraction on both corpora;
  FEAR over-predicted cross-corpus. Detail:
  results/cross-corpus/README.md. Acted-corpus numbers are not
  deployment estimates; closing the cross-corpus gap joins the
  research queue.

## 2026-12-23 — M2 group: best corrected to 74.0%

- logreg raw200 fusion 74.0% is current best (Pareto: 17KB,
  0.028ms/clip, no calibration). GB needs calibration (+10-14pt),
  logreg is hurt by it — classifier x calibration interaction.
  GB cal fusion pending (host training slow). Report:
  results/experiment-matrix/m2-report.md.
- Rules added: fusion mandatory every group; RAVDESS develop /
  CREMA-D validate, cross-corpus gap always reported.

## 2026-12-23 — GB cal fusion 75.4% (corrected)

- Leakage corrected (in-fold feature selection, leave-self-out
  calibration): face 64.4 / audio 51.9 / fusion w0.4 75.4%.
  New best, gap 4.6pt. Cost: 1.63MB + enrollment vs logreg 17KB.
- Data protocol formalized (docs/data-protocol.md): RAVDESS
  research/calibration, CREMA-D frozen validation only.
  Next: T2 temporal window; CREMA-D GLR extraction for validation.

## 2026-12-23 — E1 ROI crop rejected; T2+E1 pair review

- ROI-aligned crop hurts: fusion 70.2% vs center 75.4%, face
  58.8 vs 64.4. GLR expects its training crop convention; tight
  landmark-bbox crop is distribution shift, not free resolution.
- Pair verdict: blendshape full-window Pareto-optimal today
  (75.4% @ 28.5ms); GNM case = full-window temporal + solver v2.
  Report: results/experiment-matrix/e1-report.md.

## 2026-12-23 — CREMA-D frozen fusion validation: gap -37pt

- GNM full-window frozen config on CREMA-D: face 42.8 / audio
  23.3 / fused w0.5 40.6% vs RAVDESS 69.0/51.9/77.5. Fusion hurts
  cross-corpus (audio near chance). NEUTRAL/HAPPY transfer,
  ANGRY/SAD/FEAR do not. Extraction fine (reproj 5.7px).
- Implication: 80% dev LOAO alone is not a claimable target;
  report dev+validation pair. Next pair should attack domain
  shift (robust features / audio data) alongside dev accuracy.

## 2026-12-23 — CREMA-D layer visualization figures

- Kiji asked for face-image results on CREMA-D uploaded to GitHub:
  L1/L2 nine-panel figures for 6 emotions (actor 1001, sentence
  IEO, peak frames) + overview in results/layer-viz-cremad/,
  script harness/visualize_layers_cremad.py. CREMA-D ODbL/DbCL
  permits redistribution with attribution (unlike RAVDESS).
  Actor 1001 already used in diagnosis; no fresh validation-v2
  actors consumed.

## 2026-12-23 — Pair 3: dev 80.6% crossed, validation gap -41.6pt

- Academic domain-robust: audio per-speaker normalization +8.1pt
  dev audio (51.5->59.6); face per-actor scale F3 best (69.6);
  direction/intensity-aug cost dev accuracy. Frozen F3+A2 w0.5
  dev fused 80.6% (selection bias ~1pt noted).
- Validation v2 fresh actors 1011-1015: robust fused 39.0% vs
  baseline 33.9%; gap -41.6pt, dual target (dev>=80 AND gap<=15)
  NOT met. Normalization moved prediction collapse to NEUTRAL;
  FEAR/SAD signatures do not transfer. Feature-level fixes
  exhausted; next lever is data-side or L2 semantics.
- Engineering: XNNPACK ~4x GLR median latency host, deviation
  nil, now explicit in app CPU path. fp16 asset generated at
  build time (byte-identical verified), -7% ms, half size.
  Report: results/experiment-matrix/pair3-report.md.

## 2026-12-23 — UI/L2/sync implementation; Actions disabled

- Four-screen UI (Live/Benchmark/Calibrate/Settings, indigo/
  vermillion), overlay dropdown six modes with lazy L2 derivation,
  L2 geometry (canonical, Voronoi face-boundary-clipped, Delaunay
  strain, contours, symmetry, gaze, head pose), ns TimelineBuffer,
  ClockOffsetEstimator. L2 unit tests pass locally (kotlinc+JUnit,
  6 tests). Full Gradle build not yet verified: sandbox Java
  localhost sockets hang (Gradle daemon cannot connect) and pop-os
  load was ~17/14 cores (CI priority, deferred). Verify on pop-os
  or device before claiming CI-green.
- Kiji: no GitHub Actions. Workflows are workflow_dispatch-only,
  self-hosted; pushes trigger nothing hosted.

## 2026-12-23 — Pair4: multi-corpus closes gap, dev now binding

- Multi-corpus training (RAVDESS+CREMA-D 1001-1015, validate
  1016-1020): GNM fused dev 74.2 / val 69.1, gap -5.1pt (was
  -41.6). Gap half of dual target passes, dev half fails.
  Audio val 24.4->53.0: collapse was training data, not features.
- GNM now validation leader; MediaPipe stays default main path,
  GNM research path pending device fps gate (benchmark mode in
  app, desktop proxy ratios only). FEAR binding class (33/69).
- Validation actors 1016-1020 consumed; next round fresh actors.

## Open questions

- Learned-weight license/data source (RAVDESS-trained weights).
- GLR on-device fps/thermal (replace vs augment vs drop MediaPipe).
- Mixed-precision int8 (sensitive layers in fp16) deviation budget.
- Real-world (spontaneous, Japanese display rules) validation vs
  acted-corpus baselines.
- Lip-reading accuracy of MediaPipe vs GLR lip landmarks.
- Micro-expression layer: exploration only (see 2026-12-23 entry);
  promotion gated on GLR device fps, 60/120 fps capture, and the
  landmark jitter noise floor.
- Camera/audio clock offset calibration on device (skew figures are
  estimates until then); L2 registry implementation shape.

## 2026-12-24 shipped-weights validation

- Question: real accuracy of APK-shipped CREMA-D-only blendshape
  logreg (trained 1011-1015) vs research best val 69.1%.
- Zero-tuning on fresh actors 1021-1025 (410 clips): face 60.0%,
  diff -9.1pt. Gap bundles face-only vs fusion, blendshape vs GNM,
  CREMA-D-only vs multi-corpus training; actors differ from the
  research number, not paired. Audio/fused not shipped as learned
  weights (voice rule-based), so not measured.
- Weakest NEUTRAL recall 30%, ANGRY 41%; HAPPY 90%.
- Actors 1021-1025 consumed. Archive: results/shipped-weights/.

## 2026-12-24 Phase-1 retrospective + phase-2 plan
Kiji called convergence then asked for retrospective before phase 2.
Shipped clean weights measured val 60.0% face-only (actors
1021-1025), -9.1pt vs research fused 69.1. Retrospective +
phase-2 plan in results/retrospective-phase1.md: architecture and
dual-number discipline validated; 80% dual target unmet (dev
74.2/val 69.1, gap half passes); simple-model ceiling, RAVDESS
weight license, unmeasured GLR device fps, fp16 asset gap, FEAR
binding class. Phase-2 proposal: primary target = license-clean
val >=75, CREMA-D full-corpus training pool first, deep-model A/B
after data scale-up. Awaiting Kiji decisions listed in the doc.

## 2026-12-24 GNM GLR device fps (Fold8)
Kiji measured on his Fold8: GNM GLR approx 9-10 fps, close to the
>=10 fps sustained gate. CPU vs GPU path not yet confirmed; sustained
>=3 min run and thermal behaviour still owed before the gate verdict.
Live-screen layout bug from the same session (panel text over video)
fixed: video fixed at 55% height and clipped, opaque panel below.

## 2026-12-24 Solver Kotlin port + GLR face emotion un-degraded
Kiji: GLR without the solver has no point. Ported
harness/glr_expression_solver.py to app GlrExpressionSolver (ALS:
2D similarity + ridge expression, 350 free dims, tongue/iris/pupil
locked, variance weights, precomputed Cholesky, warm start 2 iters
after cold 4). Basis asset generated at build time from SHA-pinned
gnm_head.npz + GLR metadata (harness/make_solver_asset.py): 729
landmark subset, int16 per-dim quantized, 1,028,544 B (vs 53 MB
npz); Gram+Cholesky computed at init. GLR backend now emits 383
expression coefficients per frame; face emotion via
GnmLearnedEstimator (logreg, mean+|peak|, top-100 variance features
selected by actor CV in training pool, C=0.01), weights trained
CREMA-D actors 1001-1015 only (1,217 clips, ODbL/DbCL, no RAVDESS),
frozen validation actors 1016-1020 face-only 47.8% (404 clips;
NEUTRAL recall 6.8% binding). Below pair-4 GNM face val 59.7
(multi-corpus + GB + calibration) and shipped blendshape 60.0
(different actors): clean-data GNM classifier is the phase-2 data
scale-up target, not a solved number. Solver budget ~2.8M double
ops/frame warm (est. 1-3 ms phone, unverified on device; harness
warm 3.4 ms host CPU). Backend-switch UI (Live/Benchmark/Settings)
committed in the same change.

## 2026-12-24 Heterogeneous architecture simulation (relative)
Kiji: simulate CPU / CPU+GPU / CPU+GPU+NPU in the harness for
relative numbers before device delegate data. Discrete-event
pipeline sim (harness/hetero_sim.py, run on pop-os): GLR anchored
100 relative units, solver 3, preprocess/overlay 2, classifier/
audio 1; energy coefficients CPU 1.0/GPU 0.6/NPU 0.25 assumed.
At assumed nominal speedups GPU s=2 / NPU s=3 vs CPU-only:
throughput 1.89 / 2.69, latency 0.53 / 0.38, energy-per-frame
proxy 0.35 / 0.15; frame reuse 0.5 roughly doubles throughput
again (staleness cost unpriced). At equal speedup GPU~NPU
throughput; NPU case = achievable speedup + energy, and NNAPI
operator fallback (s~1) would nullify it. CPU parallelism is
second-order (+4-18%). Conclusion: delegate selector + scheduling
layer justified if measured speedup >=2; custom kernels not
justified. All numbers relative/simulated; calibrate with Fold8
Benchmark CPU/GPU/NNAPI sustained runs, then re-run.
results/hetero-sim/.

## 2026-12-24 GLR input resolution + canonical ROI (phase-2 pair 1 eng)

- Question: below-448 GLR input for Fold8 9-10 fps headroom, and
  canonical detector-box+0.2 ROI vs center crop. 40 RAVDESS frames,
  fp16 XNNPACK host ratios, deviation vs ROI-x1.2 448 reference.
- Plain resize fails at 384/320/256: learned pooling tokenizer
  (28x28 stem -> 10x10 tokens) hard-fixes reshape/pooling shapes.
  Flatbuffer surgery (interpolated pooling matrices) runs at latency
  ratios 0.83/0.68/0.58 but deviation mean 5.4/10.3/44.3 px and
  coefficient RMS deviation 41-145% — unusable, far past the
  rejected int8 anchor (1.26 px). Solver reprojection hides the
  damage (similarity absorbs shift); coefficient cosine exposes it.
- Down-up information-loss proxy: 320 deviation mean 1.11 px,
  coefficient deviation 3.3%, cosine 0.9996. Pixels suffice; the
  tokenizer is the blocker. A native/fine-tuned 320 model could
  gain ~1.46x (FLOPs: spatial stem 68.9% of MACs, estimate matches
  measured surgery ratios); resize/surgery cannot deliver it.
- Canonical ROI vs center: deviation median 1.63/mean 3.36 px,
  coefficient deviation 17%; normalized reprojection/variance
  slightly favour center (14.2 vs 15.0 orig px). No evidence to
  switch crops (deviation is not accuracy; detector-ROI emotion
  A/B still untested). Keep 448 + center crop. results/glr-resolution/.

## 2026-12-24 Phase-2 pair 1 academic: clean val >=75 met (GNM)

Full CREMA-D training (actors 1001-1080, 6,540 clips; val
1081-1091, 902 clips frozen, zero tuning; dev = 5-fold
actor-grouped CV in train pool; pair-4 protocol: mean+peak,
per-actor neutral calibration, audio A2, fusion w0.5). Audio
dev 56.4/val 51.1. GNM HGB face 68.7/67.4, fused 78.3/76.1
(gap -2.2pt); blendshape HGB face 70.2/68.3, fused 78.0/74.3.
XGBoost/LightGBM cells: LightGBM best val both paths (GNM
76.4, blendshape 75.5), XGBoost best dev/worst val. Clean
target val >=75 MET on GNM path (all models) with CREMA-D-only
training — no RAVDESS weights; +7.0pt over pair-4 research
best 69.1, face-only 67.4/68.3 vs shipped 60.0. Dual dev>=80
still unmet (best 79.4). FEAR binding everywhere (fused
49.4/51.3, audio 29.2); audio is now weakest modality.
Adoption caution: 6 cells on one val set; confirm LightGBM
on dev/next fresh actors. Val actors 1081-1091 consumed for
reporting; tune on dev CV only. Next levers: audio
features/model, FEAR face dynamics, temporal features at
scale, dev-tuned fusion. results/phase2-pair1/.

## 2026-12-24 Phase-2 main config shipped in app

76.1% config exported: GNM/blendshape HGB + audio logreg + w0.5
fusion + neutral calibration, CREMA-D-only weights (ODbL NOTICE),
asset phase2_models.bin 801,885 B, Kotlin tree traversal verified
bit-exact vs sklearn on val pool (max diff 0.0), synthetic-fixture
unit test. Calibrate screen enrolls per-backend neutral face +
voice (population defaults otherwise; 76.1 assumes enrollment).
Live audio features approximate harness librosa clip features from
streaming frames — live accuracy unmeasured, not claimed.
results/phase2-export/.

## 2026-12-24 Phase-2 pair 2 academic: rich audio + FEAR dynamics

No fresh actors exist (CREMA-D 91 actors 1001-1091 all consumed in
pair 1): primary metric dev = 5-fold actor CV in train pool
1001-1080, all selection on dev OOF; 1081-1091 reported as consumed
val* only, never zero-tuning. Feature selection switched variance ->
ANOVA F (in-fold): baseline fused dev 78.3 -> 80.3 re-run control.
Rich 161-dim eGeMAPS-style audio functionals: audio dev 56.4 ->
64.4 (LightGBM), 63.2 base+rich logreg; A2 normalization essential.
GNM dynamics (std/vel/acc/phase/peak-timing, top-400): face dev
70.6 -> 74.5, FEAR face dev 60.6 -> 65.1 (phase best 65.6);
dynamics-only 58.1. Fused w0.5 both_new dev 83.6 / val* 80.6, FEAR
fused dev 67.9 -> 71.8, val* 53.9 -> 54.5 (FEAR still binding;
dev-tuned FEAR bias +0.2 gives dev FEAR 75.8, not shippable without
fresh actors). Dev >=80 met on OOF but selection-on-dev + consumed
val* = no clean >=80 claim; fresh-actor corpus needed to certify.
emotion2vec+ base deferred: ~90M params, FunASR Model License (not
Apache), ~119MB int8 third-party ONNX; research A/B only.
Adoption for engineering pair: F-selection, rich audio, G4 dynamics;
A7 LightGBM vs A8 logreg audio decided on live-parity features.
results/phase2-pair2/.

## 2026-12-24 Live bias fix: protocol alignment, asset v2

Fold8 live log: FEAR/SAD monopoly, NEUTRAL ~0, SURPRISE恒0.
SURPRISE is by design (CREMA-D 6-class; UI now shows n/a).
Reproduction (val 1081-1091, one factor at a time,
results/live-bias/): unenrolled live protocol fused acc
18.8/21.0 with FEAR 96-98% of predictions and NEUTRAL 0 —
matching the device log. Root causes: (1) audio model trained
on librosa whole-clip features but fed the app streaming
estimator over a blind trailing 4 s window incl. silence
(silence alone scored DISGUST ~0.99, fused at w=0.5; MFCC1
shift -4.1 sigma, voiced-ratio -4.1 sigma); (2) single
enrolled-calibration model fed population-default calibration
when unenrolled (clip fused 56.0, NEUTRAL recall 17.4/9.8);
(3) audio enrollment stats from 1 s subwindows vs 4 s live
features; (4) GLR whole-frame squash to 448x448 vs harness
center crop (coef RMS 2.19x, face 60.0 vs 67.4). Not factors:
MP 30 fps peak (+3.5%, acc-neutral), GNM warm solver
(identical coefficients).

Fix shipped (asset v2, 1,603,013 B): dual enrolled/population
models per modality selected by enrollment state; audio logreg
retrained on the exact app estimator over the live segment
protocol (trailing 2.5 s ending at last voiced frame, CREMA-D
only); speech gate (recency/count/ratio, else face-only);
audio enrollment from 2.5 s speech chunks, old calibration
rejected (re-enroll); GLR center square crop; UI modality +
baseline labels. Val: enrolled fused 75.1 GNM / 73.4 BS
(-1.0 pt vs librosa-audio 76.1, the cost of training on the
live estimator), population 63.1 / 66.3, NEUTRAL recall
87.9 / 68.2. Dev (1065-1080) chose dual over mixed-calibration
(78.9/65.1 vs 77.6/64.1 GNM fused). Live on-device accuracy
still unmeasured; acted-corpus protocol simulation only.

## 2026-12-24 — Debug log lifecycle (schema v2)

Kiji: the v1 log mixed old sessions under an unchanging version
number; which build / when calibration / session boundaries were
unanswerable. Decision: full lifecycle events (app, calibration,
Live, benchmark start/end pairs; backend/delegate switch, fallback,
model_load, overlay_change, calibration_rejected, log_cleared,
export_header with coverage), every event stamped with monotonic
seq + session_id + build identity (git commit + build time baked in
via BuildConfig; versionCode monotonic by default). Privacy contract
unchanged: measurements/aggregates only, no frames/audio/landmarks/
calibration values/identity. Schema: docs/debug-log.md.

## 2026-12-24 — GLR GPU delegate: drop CompatibilityList pre-check

Fold8 debug log: GLR GPU request fell back `gpu-unsupported`
(8.5 fps CPU) without ever attempting the delegate —
`CompatibilityList().isDelegateSupportedOnThisDevice` is a TFLite
device allowlist that lags new hardware; absence does not mean the
GPU cannot run it. Decision: skip the pre-check, create
GpuDelegate + Interpreter directly, fall back to CPU-XNNPACK only
on a real init exception, recording exception class + message in
the delegate_fallback event. Whether Fold8 GPU actually runs GLR
(and at what fps) is now answerable from the next benchmark log.

## 2026-12-24 — Debug log collection gate (Kiji)
Kiji: a Settings button starts collection, operate, tap again to
stop and download the latest segment. Implemented: Start collecting /
Stop & export shared by Settings+Benchmark, live elapsed/event-count
indicator, segment-only export by seq range, nothing recorded
outside a segment (collection_start carries device/build/calibration
snapshot), unmatched segment resumes after process death, clear
refused while collecting.

## 2026-12-24 — Crash capture + startup guard (app would not open)

Kiji: crash, then the app would not open, cause unknown. Likely loop:
persisted GNM GLR + GPU delegate restarts immediately in Live
composition, so a native delegate crash repeats every launch; state
files (calibration.bin non-atomic write, debug log half-append,
type-corrupt prefs) were additional startup risks. Decision:
UncaughtExceptionHandler persists a crash event (thread/exception/
capped stack/build/last lifecycle events, fsync, gate-bypassing) to a
dedicated file, imported next launch with previous_crash_* summary in
app_start/collection_start/export_header and always merged into
exports; native crashes are uncatchable, so fsynced breadcrumbs precede
delegate/interpreter create/close. StartupGuard: in-progress marker
committed before composition, cleared after 10 s stable; unstable
launch resets backend/delegate to MediaPipe+CPU, second consecutive
quarantines calibration/debug-log by rename; calibration validated
every launch, log lines sanitized, Settings getters corruption-safe,
calibration save atomic. Recovery: reopen app (safe mode if needed),
export log, send. Temporary manual recovery if still unopenable:
clear app data (loses calibration + settings + log) or uninstall/
reinstall (same loss).

## 2026-12-25 — Naming: AI research, not self-evolution (Kiji)

Kiji: the process is not called self-evolution; it is AI research.
docs/self-improvement.md renamed to docs/ai-research.md (git mv,
history preserved); current docs (README, ENGINEERING, AGENTS,
research-plan) use AI research wording. Historical entries above
keep their original wording.

## 2026-12-26 — RSI protocol + sample layers adopted into AI research

Kiji feedback: offline accuracy and perceived live quality disagree,
and the test sample is too small. Diagnosis: both are measurement
problems first — live streaming accuracy is unmeasured (offline
numbers are whole-clip features), and the only clean number, val
76.1% (902 clips, CI ±2.8pt clip-level, wider actor-clustered),
rests on a consumed actor pool; pair-2 dev 83.6 / val* 80.6 remains
uncertified, no clean >=80 claim. Decision: add
docs/rsi-protocol.md as a separate document inside AI research
(naming unchanged, Kiji 2026-12-25; RSI = recursive method only):
three recursions (error / fidelity / strategy), Solve(P) leaves
with verifier + kill criterion, pre-registered predicted gain and
score = expected Pareto gain / (GPU hours + human minutes),
prediction-error audit per hypothesis family, pair-close joint
Pareto review unchanged, anti-Goodhart rules (T1 never enters
selection; dev selection optimism reported; offline numbers
labelled whole-clip, not streaming). Sample split into T1
certification (fresh actors, one claim per set) / T2 natural
(consented, validity) / T3 live-stream with five-number report
(accuracy, NEUTRAL false alarms/min, label switch rate,
time-to-correct, ECE). Experiment registry created at
results/experiment-registry/ (pair-2 and live-bias backfilled with
retrospective/n-a predictions; eight next-pair candidates
registered proposed and score-ranked, streaming consistency first,
T1 assembly gated early in parallel). No model experiments run for
this decision; existing loop, pair rule, and corpus roles stand.

## 2026-12-26 — Sensory baseline formal full-tree run (pop-os)

Streaming-consistency five-number baseline re-run on pop-os against
the full phase2 tree (train 1001-1080 n=6,540, eval 1081-1091
n=902, 8,774 strides; eval pool is the consumed val pool, so this
is a sensory measurement, not a certification, no clean >=80
claim). Enrolled: final-stride fused 74.2% [71.2, 76.9], NEUTRAL
false alarms 25.6/min, switches 33.1/min, time-to-correct median
0.75 s / 21.1% censored, ECE 0.168; population 62.6%, 25.4/min,
35.1/min, 0.75 s / 29.3%, 0.162. Streaming-vs-whole-clip delta
-1.3 pt enrolled / -0.4 pt population (subset run had -0.2 / -2.2;
pattern does not repeat, both small vs CIs). Durable reading across
subset and formal runs: streaming cost is the trajectory (step
accuracy 55.5/47.2%, flicker low-to-mid 30s/min, ECE ~3.5x
whole-clip), not final accuracy; subset->formal is not a controlled
ablation (train size and eval pool both changed). Detail:
results/sensory-baseline/ (formal section, results_formal.csv,
sensory_baseline_formal.png).

## 2026-12-26 — T1 corpora downloaded (Emozionalmente + CaFE; EmoDB gated)

Kiji approved T1 download + pop-os formal baseline. Downloaded to
pop-os `~/mimic-harness/t1-corpora/` (raw data never committed;
detail results/sample-expansion/t1-download-ledger.md):
Emozionalmente (Zenodo 12616095 v1.1, CC BY 4.0 verified on record;
6,902 WAV / 431 actors measured, 7 classes x 986, zip 558,910,248 B,
md5 matches Zenodo; official speaker-independent split verified
disjoint, test manifest hash frozen in consumption log, no model
run). CaFE 48 kHz (Zenodo 1219621 v1.0, CC BY-NC-SA 4.0 verified;
936 WAV / 12 actors, local-only `cafe-nc/`; record v1.0 self-marks
obsolete, v1.1 = record 1478765, re-download decision open, zero
consumption so far). EmoDB NOT downloaded: Zenodo 7447302 record
licence is CC BY 4.0, not the CC0-1.0 the survey expected via audb;
gate held, re-approval under CC BY pending (still licence-clean
with attribution). Measured deviations: Emozionalmente mean
duration 3.289 s (record claims 3.81 s, not reproduced);
clips/actor skewed (median 8, max 105; one actor = 7.9% of
official test), so cluster handling must be fixed in the
certification protocol before config freeze. OGVC application
route recorded; non-commercial/university-facing terms vs
Cognitech open-source eligibility is Kiji's call. No certification
evaluation run (config not frozen; one-shot principle).

## 2026-12-26 — Licence tiers + MIT output (Kiji rule)

Kiji: anything with a licence issue is test data only, or permissive
and used with attribution; Mimic's research output ships MIT.
Implemented (audit: docs/license-policy.md): Tier A (CC BY/CC0/MIT/
Apache/BSD + attribution) may train shipped weights — Emozionalmente
and EmoDB (both CC BY 4.0; audb's CC0 listing for EmoDB conflicts
with the Zenodo record, Zenodo governs). Tier B (NC/SA/research-only:
RAVDESS, CaFE, OGVC, MEAD, ESD now verified research-only) is
test-only, never trains shipped weights, derived data never
committed, aggregates with attribution. Unverified licence = not
downloaded, not used. CREMA-D (ODbL+DbCL) adjudicated Tier B for
shipped weights: aggregate metrics are Produced Work (attribution
only), derived feature datasets would trigger share-alike, and
trained weights are grey (no official guidance) — current shipped
CREMA-D-trained weights are not claimed clean MIT; before an MIT
release either written confirmation from rights holders or Tier A
retrain (audio ready; face branch has no confirmed Tier A AV corpus
— BAUM-1/eNTERFACE'05 are unverified candidates, else T2). Code
side: GNM/MediaPipe/LiteRT/AndroidX/Kotlin Apache-2.0 Tier A
(coexist with MIT, keep Apache notices), emotion2vec weights are
FunASR custom licence = Tier B conservative, JUnit EPL-1.0
test-only. Relicensing audit: git authors are Kiji + Torque only,
no external contributors, no third-party headers in project source;
LICENSE changed Apache-2.0 -> MIT (Copyright Cognitech.DEV) with
irrevocability note for earlier versions; CONTRIBUTING/AGENTS/
NOTICE/THIRD_PARTY_NOTICES/data-protocol/rsi-protocol updated,
registry candidates annotated with training-data tier. README left
as pure technical research (no licence narrative).

## 2026-12-26 — Fine-tuning does not launder; Tier A audio retrain measured

Kiji asked whether Tier B-trained weights can be fine-tuned at the
end on MIT-clean data. Ruling written into docs/license-policy.md
and README License & data provenance section: no — fine-tuning and
distillation both keep the Tier B derivation; shipped weights are
retrained from scratch (or Tier A-only init) on Tier A data.
Architecture/hyperparameter knowledge from Tier B experiments is
the marked weak-derivative grey zone. Face-branch MIT options
(rules/blendshape mapping, enrollment-only, audio-led, wait for
Tier A AV data) documented with measured/unmeasured costs separated.
Experiment exp-tier-a-audio-retrain (pre-registered 97c9ba0 before
the run): Emozionalmente+EmoDB train splits only (3,989 clips/279
actors, test partitions untouched), rich functionals + A2
enrollment, LightGBM primary. Tier A speaker-grouped CV 54.2%
[51.7, 56.6]; consumed CREMA-D eval enrolled 43.7% [39.5, 49.1]
vs shipped Tier B-trained audio 51.6% — licence cost -7.9pt,
prediction error -2.3pt, kill criterion not triggered. Population
(no enrollment) collapses to 25.2%: enrollment is mandatory for an
audio-led shipped config. FEAR recall 9% cross-lingual.
results/tier-a-audio-retrain/.

## 2026-12-26 — Inherit upstream licences; publish all training weights (Kiji, supersedes MIT-clean rule)

Kiji revised the licence direction same day: Mimic is an
open-source project with no commercial plan, so stop optimising
for MIT-clean weights — inherit upstream licences instead, and
share every training's weights publicly in the repo. Implemented:
code stays MIT (with the plain note that MIT permits others'
commercial use of the code; restrictions live in upstream-derived
weights, no project-wide non-commercial claim); Tier A/B demoted
to provenance labels, Tier B training ban cancelled; derived
weights inherit upstream terms (RAVDESS/CaFE CC BY-NC-SA sharing,
CREMA-D ODbL/DbCL attribution + encumbered downstream,
research-only no-redistribution corpora withheld with reason,
emotion2vec per FunASR terms); raw data/fixtures still never
committed. `weights/` created with model cards: published
phase2-models-v2 (1,603,013 B), emotion-classifier-blendshape
(18,968 B), gnm-emotion-classifier (20,286 B) — all CREMA-D,
copies of app assets with SHA-256; phase2-pair2-both-new and
tier-a-audio cards marked not-persisted (trained in memory,
metrics only — bookkeeping gap, reproducible via harness scripts).
Going forward every training run publishes weights + card in the
same commit; redistribution check is the only gate; >50 MB via
LFS or card-only. Docs updated: license-policy (rewritten),
README License section, NOTICE, THIRD_PARTY_NOTICES, data-protocol,
rsi-protocol licence gate, AGENTS.md.

## 2026-12-26 — Direction revision: representation research, Android frozen (Kiji)

Kiji judged Muse's understanding of GNM insufficient and Mimic's
direction wrong; reassessment against the GNM technical report and
Prediction docs confirmed it. GNM Head is a parametric generative
prior; perception is the Prediction chain GLR -> GMR -> Fitter
(shared identity, priors, temporal) -> OpenXR Mapper (68 semantic).
Phase 1 kept only GLR edge_xxs, fixed identity at the mean, and fed
raw 383 regional-PCA coefficients to classifiers — measuring our
ALS inversion, not GNM, and disabling the identity/expression
disentanglement that is GNM's core value (population 62.6% vs
enrolled 74.2%; cross-corpus 77.5% -> 40.6%).

Decisions: (1) Android frozen, re-enters only as Phase 5 deployment
of an offline-proven representation; (2) target is now the
representation question — identity-invariant, semantically read out,
population and cross-corpus first, identity probe reported beside
emotion accuracy; dev >=80 demoted to stretch; (3) full GNM stack
in scope offline, heavy batch on Colab (personal AI Pro entitlement;
corpora downloaded in Colab from source, coefficients/metrics only
return, 20-clip CU smoke before full runs); (4) Phase 2 official
pipeline is the falsification gate — if the teacher does not beat
MediaPipe 52 on population/cross-corpus, GNM-for-emotion stops, no
classifier/data workarounds; (5) frozen until gates: RSI classifier
loops, T2 collection, delegate/live-parity, audio/fusion tuning.
Full plan: docs/research-direction.md (governs over architecture /
engineering-plan / research-plan, now phase-1 records). AGENTS.md,
ROADMAP.md, README.md updated in the same change.

## 2026-12-26 — Phase 1 representation audit: gate passes via shared identity

Ran docs/research-direction.md Phase 1 on pop-os cached landmarks
(harness/representation_audit.py; results/representation-audit/).
Arms B0 MP52 / B1 phase-1 ALS383 / A B1->OpenXR68 / B1r rescaled
ridge / A2 / B solver v2 shared identity + full-rotation pose /
B_openxr, identical protocol and classifier budget, population
primary, identity probe, cross-corpus both directions.

Findings: (1) Shared identity is the lever — B population face
64.0 dev / 65.0 val* vs B1 52.7/55.0 and B0 57.4/57.7; fused
76.3/68.9; CRE->RAV face 73.6 vs B0 53.7; reprojection 4.03 px vs
B1 6.73. Caveat: B identity is fitted from neutral clips, so its
"population" numbers consume enrollment information in the
representation; enrolled calibration still adds ~+7 pt on top.
(2) OpenXR semantic readout trades emotion for identity invariance
at every solver level (B->OX68: face dev 64.0->59.4, probe
92.8->63.0 vs chance 1.25); A/A2 likewise below their PCA parents.
Whether this is mapper design or our coefficient distribution
(RMS 0.048) being off GMR/Fitter distribution is a Phase 2 question.
(3) Phase-1 ridge scale error quantified: ridge=30 vs Gram diag
1e-7..1e-3 shrank coefficients to RMS 6.3e-6; arm A is the mapper's
near-neutral constant. Rescaling (B1r) alone does not move emotion
accuracy. (4) Identity leakage is universal (best probe 63.0%).
(5) Top25-per-region (75 dims) matches full B.

Gate: B beats B1 on population accuracy and probe — Phase 1 gate
passes, Phase 2 official-pipeline teacher justified, sharpened to:
GMR identity without neutral enrollment vs B, mapper trade on
in-distribution coefficients, teacher vs B0 falsification gate.
No weights published (CV fold models, no adopted configuration).
Mapper provenance: google/gnm-expression-mapper-v4 rev 90363294,
model.tflite sha256 3ad858ea... verified vs upstream checksums;
pop-os footprint in docs/pop-os-resources.md.

## 2026-12-27 — Zero-enrollment B: identity lever is enrollment-bound

Kiji 批准补跑 B 的零 enrollment 版（与 Colab 冒烟并行）。三变体
预注册、同协议：B_self（全帧拟合 identity）、B_head（前 10 帧）、
B_calm（最低运动四分位帧），各加 OpenXR 读出。结果
（results/representation-audit/ zero-enrollment 节，population
face dev）：B_self 55.5、B_head 56.5、B_calm 56.7，vs B1 52.7、
B0 57.4、B（neutral identity）64.0——零 enrollment 只保住 B 相对
B1 增益的 25-35%，无一变体赢 B0 face-only；fused dev 69.8-71.4
vs B 76.3。Identity probe 反而变差（94.4-95.3 vs B 92.8，chance
1.25）：从 expressive clip 估 identity 被表情污染。Reprojection
几乎不依赖 enrollment（4.05-4.21 vs B 4.03px），NEUTRAL recall
58.1 -> 36.5-44.2。Enrolled 次要行变体追近 B（face dev
69.5-69.9 vs 71.0），说明差距主要是 per-actor offset、校准可补。

结论：identity 杠杆真实但与 enrollment 绑定（本 solver/先验下单
clip 不可辨识 identity vs expression）；B 的 population 数字必须
继续带 neutral-enrollment caveat 引用。Phase 2 的关键问题因此更
尖：GMR 从外观前馈估计 identity（零 enrollment）能否追平
neutral-fitted B。无权重发布（CV fold 模型、无 adopted 配置）。

## 2026-12-27 — Phase 2 cost gate: official full stack infeasible on CPU fallback

Colab 冒烟最终结果（A100-80GB 分配、personal profile，详见
harness/colab/README.md run log）：LiteRT GPU 全委托对全部三个
模型失败，glr/gmr/detector 全 CPU fallback（litert 2.5.0，
12 线程），CU 182.06 -> 172.42。Steady per-frame 4.855 s/frame
（GLR vit_large 4.218，占 87%；tracker 0.102；GMR 0.536），
mean 85.5 frames/clip，fitter derived-only 约 103 s/clip，
OpenXR 可忽略。修正后的外推（per-clip = steady s/frame ×
mean frames + fitter-only，notebook 公式已修，旧公式给出
8.97h 为误）：518.3 s/clip，CREMA-D 7442 clip 约 1,071 小时、
约 14,036 CU（13.1 CU/h），RAVDESS 480 clip 约 69 小时、
约 905 CU。余额约 172 CU——全语料官方全栈在 CPU fallback 下
不可行，差两个数量级。

结论：Phase 2 成本门未过，未定前不跑全量。重决策选项：
降采样/keyframe（改时序语义）、GMR-only 臂（跳过 dense GLR+
Fitter，identity/expression 前馈）、GLR edge_xxs（729 点质量
降级进 Fitter）、GPU 委托修复（litert 版本/部分委托私构，
非官方路径）、子集语料（actor 子集先行 falsification gate）。
Teacher 语义本身未被否定——否定的是当前成本结构；选哪条
由 Kiji 定。无权重发布。

## 2026-12-27 — Compute division and cost gate (pop-os vs Colab)

Kiji 批准分工口径：pop-os（14 核/30GB/无 GPU，CI 优先，零边际
成本）为默认，承接一切 CPU 批量活（harness、缓存语料实验、
长跑低优先级分片、agy）；Colab（个人 AI Pro，余额约 172 CU，
A100 9.59–13.1 CU/h）只买 GPU——只跑已验证能上 GPU 的负载，
上 Colab 前 probe 证明 GPU 委托成立，CPU fallback 全量跑禁止
（冒烟实测全栈落 12 线程 CPU，是花 A100 钱买 pop-os 的活）；
每次运行预先报 CU 预算（s/clip × clip 数 × 费率），clip 0 gate
后放量，结束必断开，CU 前后余额必报，CU 只花证伪门级实验。

通用成本门：批量跑先估总成本再开跑；超预算先重设计（降采样/
子集/换臂），不靠换机器解决数量级问题。Phase 2 teacher 现状
518 s/clip 两边都不跑全量，先降 per-clip 成本。规则同步写入
~/AGENTS.md 常驻条目与 docs/research-direction.md Compute plan。
