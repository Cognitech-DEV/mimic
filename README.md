# Mimic

[![CI](https://github.com/Cognitech-DEV/mimic/actions/workflows/ci.yml/badge.svg)](https://github.com/Cognitech-DEV/mimic/actions/workflows/ci.yml)

Open-source, on-device Android app that drives a stylized 3D avatar head from
your front camera in real time, built on Google's
[GNM](https://github.com/google/GNM) (Generative aNthropometric Model).

> **Status: pre-alpha.** This repository currently contains the project
> architecture, build/CI setup, and interface definitions. The live
> tracking-to-avatar pipeline is under active development; see
> [ROADMAP.md](ROADMAP.md). Nothing here is a finished product yet.

Mimic is a [Cognitech](https://github.com/Cognitech-DEV) open-source asset:
a public, installable demonstration of on-device digital-human technology,
and a reusable expression-capture component for XR, robotics, and animation
pipelines. It is not an official Google or GNM product.

## Why

- **On-device, no account, no cloud.** Camera frames never leave the phone.
  No telemetry by default.
- **Anatomically complete head.** GNM models skin, eyeballs, teeth, gums,
  and tongue in one topology (17,821 vertices), driven by a 383-dimension
  expression space.
- **Standard export.** Expression output maps to the 68 OpenXR blendshapes,
  exportable as JSON/CSV curves for downstream tools.
- **Apache 2.0**, end to end, including the GNM model itself.

## Architecture

```
Front camera (CameraX)
  -> Face tracking (MediaPipe Face Landmarker: 478 landmarks + 52 blendshapes)
  -> Expression solver (landmarks/blendshapes -> GNM expression + head pose)
  -> Avatar renderer (GNM head mesh, blendshape-delta deformation)
  -> Optional export (video, OpenXR 68 blendshape curves JSON/CSV)
```

A second-stage accuracy mode using GNM Prediction's GLR `edge_xxs` landmark
regressor is planned once on-device frame rates are benchmarked; personal
identity fitting (GNM Prediction GMR + Fitter) is a cloud/offline step that
sends only the 253-dimension identity vector to the phone. See
[docs/architecture.md](docs/architecture.md).

Package layout (`dev.cognitech.mimic`):

| Package | Responsibility |
| --- | --- |
| `camera` | CameraX frame source |
| `tracking` | Face observation interfaces and MediaPipe implementation |
| `solver` | Observation -> GNM expression / pose solving |
| `renderer` | Avatar mesh rendering |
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
