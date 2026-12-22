# Third-Party Notices

Mimic is licensed under the Apache License 2.0. It builds on the following
third-party components. Model weights and other binary assets are not stored
in this repository; they are fetched from upstream at pinned versions with
SHA-256 verification (see `tools/asset-pipeline/`).

## GNM (Generative aNthropometric Model)

- Source: https://github.com/google/GNM
- License: Apache License 2.0
- Copyright: Google LLC
- Used for: parametric head model (17,821 vertices; 253-dimension identity,
  383-dimension expression), OpenXR blendshape mapping, and (planned)
  GNM Prediction landmark/mesh regression.
- Asset pinning: `gnm_head.npz` (53,838,789 bytes) and related files are
  downloaded from the official Hugging Face repository
  (https://huggingface.co/google/gnm-v4) at a pinned revision; checksums are
  recorded in the asset manifest before first release use.

## MediaPipe

- Source: https://github.com/google-ai-edge/mediapipe
- License: Apache License 2.0
- Copyright: Google LLC
- Used for: Face Landmarker (478 3D landmarks, 52 blendshape scores,
  facial transformation matrices) via `com.google.mediapipe:tasks-vision`.
- The Face Landmarker model bundle `face_landmarker.task` (float16, v1,
  3,758,596 bytes, SHA-256
  `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`) is
  fetched at build time from Google's official distribution
  (storage.googleapis.com/mediapipe-models) and verified against that
  checksum; it is not committed to this repository.

## LiteRT

- Source: https://github.com/google-ai-edge/LiteRT
- License: Apache License 2.0
- Copyright: Google LLC
- Used for: on-device inference runtime for TFLite-format models
  (planned GLR `edge_xxs` accuracy mode).

## CameraX and AndroidX

- Source: https://developer.android.com/jetpack/androidx
- License: Apache License 2.0
- Copyright: The Android Open Source Project
- Used for: camera capture, lifecycle, Compose UI, and related Jetpack
  libraries.

## Kotlin and Jetpack Compose

- Source: https://kotlinlang.org / https://developer.android.com/compose
- License: Apache License 2.0
- Copyright: JetBrains s.r.o. and Google LLC / Android Open Source Project

---

If you redistribute Mimic or derivative works, retain this file, `LICENSE`,
and `NOTICE`, per the Apache License 2.0 attribution requirements.
