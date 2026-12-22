# Roadmap

Mimic is a Cognitech open-source technology asset. Milestones are ordered by
dependency, not by calendar; dates are added when a milestone is staffed.
Performance figures below are targets to verify on real devices, not claims.

## v0.1.0 — Project foundation (current)

- [x] Repository, license, third-party notices, contribution policy (DCO)
- [x] Android project architecture (Kotlin + Compose, layered packages)
- [x] CI: lint + unit tests + debug APK artifact on push/PR
- [x] Release workflow: signed APK + AAB on `v*` tags
- [ ] Gradle wrapper committed; GitHub Actions pinned to SHAs
- [ ] Benchmark device pair selected (one flagship, one mid-range)

Acceptance: a fresh clone builds in CI and produces an installable debug APK.

## v0.2.0 — Live tracking spike

- [x] CameraX front-camera preview with permission onboarding
- [x] MediaPipe Face Landmarker integration (478 landmarks, 52 blendshapes;
      facial transformation matrix deferred to solver work)
- [x] Debug overlay: fps, inference time, landmark visualization,
      key blendshape scores
- [ ] On-device benchmark report (flagship + mid-range)

Acceptance: stable landmark tracking on both benchmark devices with measured
frame rate and latency published in the repo.

## v0.3.0 — Emotion estimation

- [x] Emotion estimator interface (label probabilities, valence, arousal,
      confidence) with a transparent rule-based baseline
- [x] Emotion readout in the debug overlay
- [ ] Evaluate a learned emotion model against the baseline
- [ ] Emotion timeline recording (on-device only, opt-in)

## v0.4.0 — Speech recognition

- [x] Speech engine interface (partial/final transcripts, on-device flag)
- [ ] First engine implementation (platform recognizer vs bundled
      on-device model — decision pending)
- [ ] Microphone permission onboarding; transcript UI
- [ ] Combined expression + speech event timeline

## v0.5.0 — GNM perception path

- [ ] Benchmark GNM Prediction GLR `edge_xxs` (729 dense landmarks,
      ~33 MB) on benchmark devices: frame rate, latency, thermals
- [ ] Expression fitting: dense landmarks -> GNM expression parameters
      (identity separated; unobservable dimensions locked)
- [ ] Emotion estimator input switched from 52 blendshapes to GNM
      expression features; A/B against the MediaPipe path
- [ ] Decision recorded with measurements: GLR replaces, augments
      (keyframes/calibration), or is dropped

Acceptance: measured numbers published; emotion quality compared on the
same recorded sessions for both perception paths.

## v0.6.0 — Session timeline and export

- [ ] Combined expression + emotion + transcript timeline (on-device,
      opt-in recording)
- [ ] Export session data (JSON/CSV) with timestamps
- [ ] Session replay from exported data

## v1.0.0 — Distribution

- [ ] Distribution beyond GitHub Releases evaluated (F-Droid, Google Play)
- [ ] Name/trademark check completed before any store listing

## Non-goals

- Avatar rendering (explicitly out of scope; GNM is a perception and
  expression-representation layer here)
- On-device identity reconstruction (GMR is ~1.9 GB)
- Full GNM Body model in the phone app
- Multi-face tracking (revisit after v1.0)
