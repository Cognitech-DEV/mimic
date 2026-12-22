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

## v0.5.0 — Avatar driving (GNM module)

- [ ] Offline asset pipeline: GNM head -> blendshape-delta asset
      (68 OpenXR blendshapes, fp16), pinned version + SHA-256
- [ ] Expression solver: MediaPipe observation -> GNM expression + head pose,
      neutral-expression calibration, expression gain controls
- [ ] Stylized avatar rendering (clay/low-poly; no hair/texture in GNM)
- [ ] Split view: camera preview + avatar

Acceptance: avatar follows expression and head pose in real time;
30 fps / <100 ms end-to-end latency verified or the measured numbers
published with the bottleneck identified.

## v0.6.0 — Capture and export

- [ ] Record avatar video
- [ ] Export OpenXR 68 blendshape curves (JSON/CSV) with timestamps
- [ ] Session replay from exported curves

Acceptance: exported curves re-import and reproduce the recorded performance.

## v0.7.0 — Accuracy mode (conditional)

- [ ] Benchmark GNM Prediction GLR `edge_xxs` (33 MB) on benchmark devices
- [ ] If frame rate allows: GLR-based dense-landmark solving mode
- [ ] Otherwise: GLR for calibration/keyframes only, documented as such

Acceptance: decision recorded with measurements either way.

## v1.0.0 — Personal avatar and distribution

- [ ] Cloud/offline identity fitting (GNM Prediction GMR + Fitter);
      only the 253-dimension identity vector reaches the phone
- [ ] Explicit consent flow and privacy disclosure for cloud fitting
- [ ] Distribution beyond GitHub Releases evaluated (F-Droid, Google Play)
- [ ] Name/trademark check completed before any store listing

Acceptance: a user can enroll their own identity, drive it on-device, and
delete it completely.

## Non-goals

- On-device identity reconstruction (GMR is ~1.9 GB; cloud/offline only)
- Full GNM Body model in the phone app
- Photorealistic texture or hair (not in GNM)
- Multi-face tracking, live-streaming output, custom avatar import
  (revisit after v1.0)
