# Engineering plan — GNM perception path (v0.5)

Status: approved direction (2026-12-22). Mimic does not render an avatar.
GNM is the perception and expression-representation layer; emotion
estimation and voice emotion recognition are interpretation modules on top.

## Goal

Replace/augment the MediaPipe expression signal with a finer,
identity-separated GNM expression representation, and prove with
measurements whether emotion estimation improves.

## Minimal stack (only what we need)

| Piece | Take | Leave |
|---|---|---|
| GNM Prediction | GLR `edge_xxs` (`glr_head_small_v4_0`, 448x448 uint8 in, 729 landmarks + per-point variance out, ~33 MB fp32 TFLite) | GLR `vit_large` (~1.6 GB), GMR mesh regressor (~1.9 GB), cloud Fitter |
| GNM Shape | Expression basis as parameter space (383 dims) | Mesh rendering, textures, teeth/tongue geometry, Body model, OpenXR mapper |
| MediaPipe | Coarse face localization / ROI, fallback signal, frame interpolation | — |

Pipeline: MediaPipe ROI -> GLR dense landmarks -> variance-weighted
expression fitting -> emotion estimation -> module events.

## Expression dimensionality reduction — basis

1. **Statistical**: the 383-dimension expression basis is a principal-
   component decomposition; coefficient energy concentrates in leading
   dimensions. Truncation at 95%/99% cumulative energy is standard 3DMM
   practice and will be reported with measured energy retention.
2. **Anatomical**: expression is region-structured (eye regions 200,
   lower face 150, tongue 32, iris 1). Tongue/iris are not observable
   from a front camera and are locked to zero; emotion-relevant signal
   is in eye regions and lower face.
3. **Task**: emotion discrimination needs only the emotion-relevant
   subspace. Reduction (PCA truncation and/or FACS action-unit mapping
   and/or supervised LDA) is accepted only if emotion classification on
   the same recorded sessions does not degrade (A/B gate below).

Identity (253 dims) is never fitted per frame: fixed neutral or
estimated once at calibration; per-frame solving is expression-only.

## Quantization and distillation

- Official GLR models ship as fp32 TFLite only; no quantized variant is
  provided.
- **Quantization**: post-training quantization (PTQ) with the LiteRT
  converter plus a small calibration set — no training required. fp16
  first (near-lossless), int8 second (accuracy must be measured).
  Quantization-aware training is a fallback only if PTQ accuracy fails.
- **Distillation**: requires our own training pipeline (teacher outputs,
  dataset, student training). Deferred; only if PTQ + frame-skipping
  cannot meet the frame-rate budget.

## Optimization order

1. ROI crop from MediaPipe localization; GLR on crop only.
2. Frame skipping: GLR at 10-15 fps, MediaPipe blendshapes interpolate.
3. Expression reduction per the basis above.
4. PTQ fp16, then int8 with measured accuracy.
5. Distillation (deferred, own training).

## Stages and acceptance

1. **Benchmark**: GLR `edge_xxs` fp32 on flagship + mid-range devices.
   Report fps, latency, thermals, memory. Gate: sustained >=10 fps on
   mid-range, else GLR becomes keyframe/calibration-only.
2. **Fitting**: variance-weighted ridge solve to expression parameters;
   unobservable dims locked; identity fixed. Gate: landmark reprojection
   error reported; solver unit-tested on recorded observations.
3. **Emotion A/B**: same recorded sessions through MediaPipe path and
   GNM path; compare emotion label stability and agreement with
   self-reported labels. Gate: GNM path not worse; improvement claim
   only with numbers.
4. **Quantization**: PTQ fp16/int8 vs fp32 on the same benchmark.
   Gate: landmark error delta and fps delta published.

## Risks

- GLR phone frame rate is unverified (desktop ~131 ms/frame on 12 cores).
- 448x448 input is large; ROI quality bounds landmark quality.
- Emotion-from-expression is a probabilistic signal, not ground truth;
  UI and docs must keep confidence visible.
- Model assets are fetched at build time with pinned SHA-256; the GLR
  model download source and checksum must be pinned like MediaPipe's.

## Voice emotion (SER, not STT)

The voice module estimates emotion from prosody and timbre — pitch (F0)
level/range/contour, energy, speaking rate and pauses, voice quality and
spectral balance. It does not transcribe speech.

### Theory basis

- Arousal is carried by physically direct acoustic cues (pitch, energy,
  rate) and is estimated reliably from voice. Valence depends on finer
  timbre/spectral detail: anger and joy can both be loud, fast, and
  high-pitched. Binary arousal classification exceeds 90% in classic
  studies; binary valence stays below 80%.
- Valence cues: timbre/spectral balance (discriminates same-pitch,
  same-loudness emotions), formant position (positive valence -> higher
  F2; unpleasant -> F1 up, F2 down; Scherer component process model),
  spectral energy distribution (tracks pleasantness), smaller intensity
  variation for positive emotions, F1-region energy and slower rate for
  pleasantness (cross-cultural).
- eGeMAPS (Eyben et al. 2016) is the standard 88-feature acoustic set.

### Route comparison (IEMOCAP 4-class anchor)

| | Handcrafted: eGeMAPS + small classifier | Model: emotion2vec+ base |
|---|---|---|
| Accuracy | UAR ~58.8% | WA ~71.8% (linear probe) |
| Size | classifier <1 MB | ~90M params; ~90 MB int8 |
| Inference | CPU real-time, ms-level | Transformer per utterance; phone latency unverified |
| Training | classifier head trained by us; speaker normalization ours | pretrained, zero-training |
| License | feature definitions public | FunASR model license; commercial terms to verify |

Plan: handcrafted route first (fast, interpretable, same shape as the
face module), model route as measured A/B upgrade. Acted-corpus numbers
will drop in the wild for both; the relative gap is the decision input.

### Fusion with face

Dimensional weighted fusion (`WeightedEmotionFusion`): valence is
face-dominant (initial 0.7/0.3), arousal is voice-dominant (0.65/0.35).
Weights are modulated by per-modality reliability (face visibility/pose;
voice SNR/voiced ratio); absent modality passes through. Label
probabilities use log-linear pooling. Voice windows (3-4 s, VAD-aligned; see window experiments below)
align to the face frame clock and decay after 2 s without speech. Weights are
calibrated on recorded dual-modal sessions (face-only vs voice-only vs
fused), not fixed by fiat.

Speaker baseline normalization is required (timbre/pitch differ by
person); voice characteristics are used only for normalization, never
for speaker identification.

## Window and fusion experiments (RAVDESS 8 actors, LOAO)

Trailing-window simulation (decision at clip end with W seconds of
history), per-actor baseline calibration, logistic regression:

- Face only: 0.5s 52.9% -> 2s 59.0% -> 3s 60.8% -> 4s 61.7%
  (mean+peak window features)
- Audio only: 0.5s 28.1% -> 1.5s 40.4% -> 4s 44.0%; short windows are
  nearly unusable and trailing windows include sentence-final silence,
  so runtime audio windows must be VAD-aligned to voiced segments.
- Late fusion (log-linear 0.7 face / 0.3 audio) beats early concat on
  modularity at equal accuracy; best face 3s x audio 4s = 68.8%
  (FEAR 31/64, SAD 40/64); matched 2s windows = 64.8% latency tradeoff.
- Audio rescues FEAR/SAD: audio-only FEAR 31/64, SAD 30/64 vs face-only
  1/64 and 9/64 (full-clip features).
- Cost: face feature extraction measured 28.5 ms/frame CPU (15 fps);
  window length adds decision latency, not compute, if rolling
  statistics are maintained incrementally. Naive recomputation scales
  linearly with window and must not be used.

Runtime design (as shipped after the 2026-12-24 live-bias fix,
results/live-bias/): asynchronous dual windows — face trailing 3 s, audio trailing 2.5 s speech
segment ending at the last voiced frame, gated on recency/voiced
count/ratio (no speech = face-only, never score silence), 0.25 s
decision stride, ring buffers with incremental
mean/peak statistics, per-modality reliability (face visibility x
calibration convergence; audio SNR/voiced ratio) modulating fusion
weights, progressive cold start (short window first, accuracy upgrades
as windows fill and baseline converges).

## Perception base decision (2026-12-23)

Camera -> FacePerceptionSource and mic -> AudioPerceptionSource are
the generic base; emotion, lip reading and future apps sit on top.
MediaPipe Face Landmarker is the current face backend; GNM GLR is a
candidate second backend behind the same interface, benchmark-gated.

## L2 derived signals (decision 2026-12-23)

Catalog and API prototypes: [api-layers.md](api-layers.md). Both L1
(raw) and L2 (derived) stay open to apps. Implementation order by
dependency and validation value. Timing/synchronization foundation
landed first (2026-12-23): SignalTiming header, aligned queries,
AlignmentReport, SyncHealth, sensor/hardware capture timestamps;
on-device clock-offset calibration remains.

1. Canonical landmarks (Procrustes) + region metrics + symmetry:
   pure functions on L1, unit-testable, both backends.
2. Head pose + gaze on MediaPipe (enable transformation matrix;
   iris + eyeLook fusion), with a calibration harness reporting
   angular error; GLR gaze only after iris-ring following behavior
   is measured against MediaPipe on identical recordings.
3. Eye state/blink events, mouth kinematics, voice prosody
   aggregates, voiced segments, signal quality.
4. Action-unit mapping validated in harness (blendshape -> AU)
   before any app consumes it; geometric family (Delaunay strain
   before Voronoi features; contours after solver mesh depth).
5. Personal-baseline service with the emotion calibration work.

Each L2 signal lands with unit tests and, where a labeled harness
exists, a measured error; interfaces freeze only after the second
backend implementation passes the same tests.
