# Third-Party Notices

Mimic's own code and documentation are licensed under the MIT License
(see `LICENSE`; versions before 2026-12-26 were Apache License 2.0, and
that grant remains irrevocable for those versions). It builds on the
following third-party components, which remain under their own licences
(mostly Apache License 2.0) and are not re-labelled MIT. Data licensing
tiers (Tier A permissive-with-attribution vs Tier B test-only) are
defined in `docs/license-policy.md`. Model weights and other binary assets are not stored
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

## Training / test data attribution (Tier A)

- **Emozionalmente** (Italian emotional speech, Catania, Wilke &
  Garzotto, IEEE TASLP 2025): CC BY 4.0, DOI 10.5281/zenodo.12616095,
  https://www.openslr.org/161/ . Tier A: may train shipped weights.
- **EmoDB** (German emotional speech): CC BY 4.0 per Zenodo record
  7447302. Tier A: may train shipped weights, with attribution.

Tier B data (RAVDESS, CaFE, CREMA-D for shipped weights, OGVC, MEAD)
is test/dev-only and never trains shipped weights; see
`docs/license-policy.md` for the full audit, including the CREMA-D
ODbL/DbCL adjudication and emotion2vec (FunASR custom licence,
Tier B, not shipped).

## Harness / test-only components

- scikit-learn (BSD-3-Clause), librosa (ISC), LightGBM (MIT),
  XGBoost (Apache-2.0): research harness tools, not shipped in the app.
- JUnit 4.13.2 (EPL-1.0): test dependency only, not in shipped binaries.
- CameraX camera-core includes libyuv (BSD-3-Clause) parts.

---

If you redistribute Mimic or derivative works, retain this file, `LICENSE`,
and `NOTICE`, per the MIT and Apache License 2.0 attribution requirements
of the respective components.
