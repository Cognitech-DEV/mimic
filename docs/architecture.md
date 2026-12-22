# Architecture

Mimic is a multi-module, on-device perception app. There is no avatar:
GNM is used as a perception and expression-representation layer, not as a
rendered character.

## Pipeline

```
Front camera (CameraX)
  -> perception (today: MediaPipe Face Landmarker, 478 landmarks +
     52 blendshapes; target: GNM Prediction GLR dense landmarks)
  -> expression representation (GNM expression parameters, identity
     separated from expression)
  -> interpretation modules (emotion estimation, ...)
  -> module events (expression / emotion / transcript timelines)

Microphone
  -> speech engine (pluggable) -> transcript events
```

Modules depend only on interfaces and communicate through
`core.module.ModuleEventBus`. New capabilities (gaze, gesture, pose, ...)
are added as modules without modifying existing ones.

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
