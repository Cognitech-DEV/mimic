# Contributing

Thanks for your interest in Mimic.

## Developer Certificate of Origin

Contributions are accepted under the
[Developer Certificate of Origin](https://developercertificate.org/) (DCO),
not a CLA. Sign off every commit:

```bash
git commit -s -m "Your message"
```

The `Signed-off-by` line certifies you wrote the change or have the right to
submit it under the project's MIT license (see `LICENSE`; versions before
2026-12-26 were Apache 2.0, and that grant remains irrevocable for those
versions).

## Ground rules

- Camera data stays on-device. Do not add telemetry, analytics, or network
  calls without a prior issue discussion and maintainer approval.
- Model assets and other binaries do not go into git. Add them to the asset
  pipeline with a pinned upstream version and SHA-256 checksum, and record
  attribution in `THIRD_PARTY_NOTICES.md`.
- Keep the layering: `camera -> tracking -> solver -> renderer`, with shared
  types in `core`. UI code does not call tracking or solver internals
  directly.
- Performance claims need measurements: device model, Android version, and
  the debug-overlay numbers.

## Development

Requirements: JDK 17, Android SDK 35, Gradle >= 8.9.

```bash
gradle :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
```

CI runs the same checks on every push and pull request. Pull requests from
forks run without secrets on GitHub-hosted runners.
