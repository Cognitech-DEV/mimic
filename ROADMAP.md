# Roadmap

> **Direction revised 2026-12-26** ([docs/research-direction.md](docs/research-direction.md)
> governs): Android milestones below are frozen as the phase-1 record.
> Current roadmap is the representation research phases 1-5 in that
> document; Android re-enters only at the Phase 5 gate.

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

## v0.4.0 — Voice emotion (SER, not STT)

Theory and route comparison: [docs/engineering-plan.md](docs/engineering-plan.md).

- [x] Voice emotion engine interface (prosody/timbre -> EmotionEstimate
      with reliability; arousal-primary, valence-auxiliary)
- [x] Dimensional weighted face+voice fusion (valence face-dominant,
      arousal voice-dominant, reliability-modulated) with unit tests
- [ ] Handcrafted feature extraction (eGeMAPS-style) + small classifier;
      per-speaker baseline normalization
- [ ] Microphone permission onboarding; voice readout in debug overlay
- [ ] Dual-modal A/B on recorded sessions; fusion weights calibrated
- [ ] Model route A/B (emotion2vec+ class) if handcrafted accuracy is
      insufficient; license terms verified first

## v0.5.0 — GNM perception path

Plan: [docs/engineering-plan.md](docs/engineering-plan.md).

- [ ] Benchmark GNM Prediction GLR `edge_xxs` (729 dense landmarks,
      ~33 MB fp32) on flagship + mid-range: fps, latency, thermals.
      Gate: sustained >=10 fps on mid-range, else keyframe-only
- [ ] Expression fitting: variance-weighted solve to GNM expression
      parameters; tongue/iris dims locked; identity fixed, not per-frame
- [ ] Expression reduction (PCA energy truncation / FACS mapping),
      accepted only if emotion A/B does not degrade
- [ ] Emotion A/B on identical recorded sessions: MediaPipe path vs
      GNM path, numbers published either way
- [ ] PTQ quantization fp16 then int8 (official model is fp32 only);
      landmark-error and fps deltas published. Distillation deferred
      (requires own training)

Acceptance: decision recorded with measurements — GLR replaces,
augments, or is dropped.

## Apps on the perception base

Per the 2026-12-23 architecture decision, apps consume
`FacePerceptionSource` / `AudioPerceptionSource` only:
1. emotion recognition (v0.3-v0.4), 2. lip reading (frame-level lip
landmark sequences; benchmark must include lip-region accuracy),
3. future modules via `MimicModule`.

Per the 2026-12-23 L1/L2 decision (catalog: docs/api-layers.md), a
derived-signal layer sits between base and apps; both L1 and L2 stay
open to apps. L2 candidates in dependency order, each provisional
until a second backend validates it: canonical landmarks, head pose
+ gaze (MediaPipe first), eye state/blink, mouth kinematics, voice
prosody aggregates, action units, geometric family (Delaunay strain,
Voronoi mask, contours, symmetry). No dates until staffed; gated
items (GLR-side estimators) wait on the v0.5 benchmark and solver.

## v0.6.0 — Session timeline and export

- [ ] Combined expression + emotion timeline (on-device,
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
