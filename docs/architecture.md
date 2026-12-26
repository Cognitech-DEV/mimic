# Architecture

> **Superseded as direction 2026-12-26** by
> [research-direction.md](research-direction.md). This document is the
> phase-1 Android architecture record; the app is frozen.

Mimic is a multi-module, on-device perception app. There is no avatar:
GNM is used as a perception and expression-representation layer, not as a
rendered character.

## Perception base + apps (decision, 2026-12-23)

Two application-independent measurement streams form the base; every
app consumes base interfaces only and must not depend on a backend.
Windowing, calibration and fusion are app-layer policy.

```
camera 30fps -> FacePerceptionSource  (base)
                  backend today: MediaPipe Face Landmarker
                    (478 landmarks + 52 blendshapes)
                  backend candidate: GNM Prediction GLR (v0.5)
                    (729 dense landmarks + uncertainty, 383 expression)
mic 16kHz    -> AudioPerceptionSource (base)
                  VAD + frame features (F0/energy/spectrum/MFCC)
timeline     -> TimelineBuffer ring buffers, trailing-window queries

apps (consume base, mutually independent):
  1. emotion recognition  face 3s trailing / audio 2.5s speech segment
     (VAD-gated, no speech = face-only), late fusion
  2. lip reading          frame-level lip landmark sequences
  3. future modules       registered via core.module.MimicModule
```

FaceLandmarker is MediaPipe, not GNM. GNM enters only as a second
backend behind `FacePerceptionSource`, gated by the v0.5 benchmark;
apps negotiate via `FaceSourceCapabilities` (landmark count,
expression parameter set, uncertainty availability).

The backend is user-selectable in the app (Live / Benchmark /
Settings dropdowns, persisted as `Settings.faceBackend`): switching
rebuilds the face source, overlay landmark count follows the backend
(478 vs 729), and L2 geometry is topology-aware (MediaPipe face-oval
boundary and iris indices are never applied to GLR points). MediaPipe
stays the default. GLR emits no blendshapes, so the shipped
blendshape emotion classifier is unavailable on that backend — Live
shows an explicit degradation note and fusion falls back to
audio-only rather than feeding zero features.

## L1 / L2 / L3 layers (decision, 2026-12-23)

Full catalog and API prototypes: [api-layers.md](api-layers.md).

```
L1 perception base   raw measurements (landmarks, blendshapes, audio
                     frames), backend-specific semantics
L2 derived signals   backend-independent semantics (head pose, gaze,
                     blink, action units, canonical landmarks,
                     strain/Voronoi/contour geometry, prosody, ...)
L3 apps              emotion, lip reading, micro-expression, future
                     modules; consume L1, L2, or both
```

Both L1 and L2 are open: L2 is an additive derived layer, not a
mandatory gateway, so raw information stays reachable (micro-expression
needs raw displacement/residuals; lip reading needs lip landmark
sequences; research ablations need L1). L2 shares L1 timestamps and
timeline buffers. Capability negotiation covers both layers; a signal
is derived once in L2 when two apps need it; L2 interfaces stay
provisional until a second backend implementation validates them.
Identity coefficients (253) are solver-internal and never API;
emotion estimates are L3 app outputs, not derived measurements.

Timing is part of the contract (decision 2026-12-23): every signal
carries capture interval, production time, sequence and clock domain
(`base/SignalTiming.kt`); multi-input L2 signals report measured
alignment skew, and skew beyond tolerance degrades confidence.
Capture time is never replaced by arrival time.

## Why GNM as the intermediate representation

- Identity (253 dimensions) is separated from expression (383 dimensions),
  so expression features are comparable across people.
- The expression space is finer than 52 blendshapes and region-structured
  (eye regions, lower face, tongue, iris).
- Dimensions a camera cannot observe (tongue, pupils) are locked and
  flagged unreliable for interpretation.

## Perception paths

1. **MediaPipe Face Landmarker** (current): 478 landmarks + 52 blendshapes,
   small model (3.76 MB), designed for real-time phones.
2. **GNM Prediction GLR `edge_xxs`** (target accuracy path): 729 dense
   landmarks with uncertainty, ~33 MB TFLite; phone frame rate is
   unverified and must be benchmarked before it can replace or augment
   path 1. The `vit_large` GLR (~1.6 GB) and GMR mesh regressor
   (~1.9 GB) are not phone-viable.

## Emotion estimation

Emotion is a probabilistic estimate from observable expression, exposed
with label probabilities, valence, arousal, and confidence. It is never
presented as ground truth about a person's internal state.

## Privacy

Camera frames and audio are processed on-device, never stored or uploaded
by default. Model assets are fetched at build time from official sources
with pinned SHA-256 checksums and are never committed to git.
