# Mimic

[![CI](https://github.com/Cognitech-DEV/mimic/actions/workflows/ci.yml/badge.svg)](https://github.com/Cognitech-DEV/mimic/actions/workflows/ci.yml)

Open-source, multi-module, on-device Android perception app: expression
recognition and emotion estimation from the front camera, voice emotion recognition, and extensible module interfaces. GNM (Google's
[Generative aNthropometric Model](https://github.com/google/GNM)) is the
expression-representation layer — there is no avatar.

> **Status: pre-alpha.** Live front-camera face tracking and baseline
> emotion estimation work (debug overlay); voice emotion recognition and the
> GNM dense-landmark perception path are next. See
> [ROADMAP.md](ROADMAP.md). Nothing here is a finished product yet.

Mimic is a [Cognitech](https://github.com/Cognitech-DEV) open-source asset.
It is not an official Google or GNM product.

## Why

- **On-device, no account, no cloud.** Camera frames never leave the phone.
  No telemetry by default.
- **Expression representation.** GNM separates identity (253 dimensions)
  from expression (383 dimensions), so expression features are comparable
  across people and finer than 52 blendshapes.
- **Modular.** Emotion, speech, and future capabilities plug in behind
  interfaces and communicate through module events.
- **Apache 2.0**, end to end, including the GNM model itself.

## Architecture

```
L1 perception base   camera -> face stream (MediaPipe today, GNM GLR
                     dense landmarks candidate), mic -> audio stream
L2 derived signals   head pose, gaze, blink, action units, canonical
                     landmarks, strain/contour geometry, prosody
L3 apps              emotion recognition, lip reading, future modules
                     (consume L1, L2, or both)
```

Layer catalog and API prototypes: [docs/api-layers.md](docs/api-layers.md).

A second-stage accuracy mode using GNM Prediction's GLR `edge_xxs` landmark
regressor is planned once on-device frame rates are benchmarked; personal
identity fitting (GNM Prediction GMR + Fitter) is a cloud/offline step that
sends only the 253-dimension identity vector to the phone. See
[docs/architecture.md](docs/architecture.md).

Package layout (`dev.cognitech.mimic`):

| Package | Responsibility |
| --- | --- |
| `camera` | CameraX frame source |
| `base` | L1 perception base interfaces and backends (MediaPipe, GNM GLR, mic audio) |
| `tracking` | Face observation interfaces and MediaPipe implementation |
| `solver` | Observation -> GNM expression / pose solving |
| `emotion` | Emotion estimation from expression |
| `speech` | Voice emotion recognition engine interface |
| `assets` | GNM asset manifest, checksums, loading |
| `core` | Shared value types (blendshape frames, pose) |
| `ui` | Compose UI |

## Building

Requirements: JDK 17, Android SDK 35. The Gradle wrapper jar is not yet
committed; CI installs Gradle 8.9 directly, and locally any Gradle >= 8.9
works:

```bash
gradle :app:assembleDebug
```

CI builds a debug APK on every push and pull request and uploads it as a
workflow artifact. Tagged releases (`v*`) produce a signed APK + AAB on
GitHub Releases.

Model assets are **not** stored in git. They are fetched at build/first-run
time from their upstream sources at pinned versions with SHA-256 checksums;
see `tools/asset-pipeline/` and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Privacy

All processing is on-device. The app requests only the camera permission.
Identity parameters, when personal fitting ships, are treated as
biometric-sensitive data and stored only on the device unless the user
explicitly opts into cloud fitting. See [docs/privacy.md](docs/privacy.md).

## Contributing

Contributions are welcome under the Developer Certificate of Origin (DCO);
see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Architecture: L1 perception base (camera face stream + mic audio
stream), L2 derived signals (gaze, action units, geometry), L3 apps
(emotion recognition, lip reading, future modules) consuming L1, L2,
or both. See `docs/architecture.md` and `docs/api-layers.md`.
