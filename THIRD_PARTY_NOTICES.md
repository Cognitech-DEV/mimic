# Third-Party Notices

Mimic's own code and documentation are licensed under the MIT License
(see `LICENSE`; versions before 2026-12-26 were Apache License 2.0, and
that grant remains irrevocable for those versions). It builds on the
following third-party components, which remain under their own licences
(mostly Apache License 2.0) and are not re-labelled MIT. Data licence
tiers are provenance labels defined in `docs/license-policy.md`:
weights inherit upstream licences and are published with model
cards in `weights/`. Upstream base models are fetched from their
official sources at pinned versions with SHA-256 verification (see
`tools/asset-pipeline/`), not redistributed here.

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

## Training / test data attribution

- **Emozionalmente** (Italian emotional speech, Catania, Wilke &
  Garzotto, IEEE TASLP 2025): CC BY 4.0, DOI 10.5281/zenodo.12616095.
- **EmoDB** (German emotional speech): CC BY 4.0, Zenodo 7447302.
- **CREMA-D** (Cao et al. 2014): ODbL 1.0 / DbCL 1.0. Published
  CREMA-D-trained weights inherit these terms (see `weights/`).
- Tier B corpora (RAVDESS, CaFE CC BY-NC-SA; OGVC, MEAD, ESD
  research terms): may train; derived weights inherit upstream
  terms and are shared only where redistribution is permitted —
  see `docs/license-policy.md`. emotion2vec weights are under the
  FunASR custom licence; not trained on or shipped so far.

## Harness / test-only components

- scikit-learn (BSD-3-Clause), librosa (ISC), LightGBM (MIT),
  XGBoost (Apache-2.0): research harness tools, not shipped in the app.
- JUnit 4.13.2 (EPL-1.0): test dependency only, not in shipped binaries.
- CameraX camera-core includes libyuv (BSD-3-Clause) parts.

---

If you redistribute Mimic or derivative works, retain this file, `LICENSE`,
and `NOTICE`, per the MIT and Apache License 2.0 attribution requirements
of the respective components.
