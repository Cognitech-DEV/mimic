# Engineering plan — GNM perception path (v0.5)

Status: approved direction (2026-12-22). Mimic does not render an avatar.
GNM is the perception and expression-representation layer; emotion
estimation and speech recognition are interpretation modules on top.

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
