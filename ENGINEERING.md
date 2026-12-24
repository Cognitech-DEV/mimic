# Mimic — engineering results

What is actually built and running on a real phone (Galaxy Z Fold8),
as opposed to what the research measured offline. Research results:
[README.md](README.md). Process: [docs/self-improvement.md](docs/self-improvement.md).

Status: pre-alpha debug APK, built and verified on the project dev host
(pop-os; GitHub Actions not used). No signed release yet.

## App: four screens

| Live | Benchmark | Calibrate | Settings |
|---|---|---|---|
| ![Live](docs/assets/ui/01-live-landmarks.png) | ![Benchmark](docs/assets/ui/02-benchmark.png) | ![Calibrate](docs/assets/ui/03-calibrate.png) | ![Settings](docs/assets/ui/04-settings.png) |

Design source: Figma (indigo `#23206E` + vermillion `#C8392B`, modern
minimal line style, 390×844 portrait). Screenshots above are the design
mockups the Compose UI implements; on-device layout fixes (video area
fixed at top 55% with clipping, probability panel opaque below) came
from Fold8 field reports.

- **Live** — camera preview, overlay dropdown (6 modes), backend
  dropdown (MediaPipe / GNM GLR), 7-row emotion probability bars
  (SURPRISE shows n/a: the shipped 6-class model has no such class),
  valence/arousal/confidence readouts, modality + calibration-state
  labels, "probabilistic estimate, not a diagnosis" disclaimer.
- **Benchmark** — backend + delegate selection, Record session,
  sustained fps / frame latency / thermal bucket sequence, ≥10 fps
  verdict, actual-delegate status line.
- **Calibrate** — neutral enrollment (face + voice), convergence
  indicators; baselines stored on-device only.
- **Settings** — privacy statement, permissions, backend/delegate
  selectors, debug-log collection controls, version/build identity,
  model attribution, license.

## Overlay: six switchable L2 visualizations

Dropdown-selected, lazily computed (only the selected mode plus
subscribed signals), default-set budget <2 ms/frame:

| Landmarks | Contours | Voronoi (face-boundary clipped) |
|---|---|---|
| ![Landmarks](docs/assets/ui/01-live-landmarks.png) | ![Contours](docs/assets/ui/01b-live-contours.png) | ![Voronoi](docs/assets/ui/01c-live-voronoi.png) |

Modes: Landmarks (478/729 points by backend), Contours (level sets),
Voronoi (cells clipped to the real face-oval polygon for MediaPipe,
convex hull for GLR — never MediaPipe indices applied to GLR points),
Strain field, Symmetry field, Gaze vectors. Overlay coordinates go
through the same FILL_CENTER transform as the preview; the first
device build mapped normalized coordinates by stretching, which
squashed Voronoi into a horizontal ellipse and dropped gaze points
below the eyes — fixed by unifying preview/analysis aspect (640×480)
and mapping through the crop transform.

![Overlay dropdown](docs/assets/ui/01g-live-dropdown-expanded.png)

## Architecture as built

```
L1  base/       PerceptionBase: FacePerceptionSource + capabilities,
                AudioPerceptionSource, AudioFrame, TimelineBuffer (ns),
                SignalTiming (capture interval / produced / clock domain)
    backends    MediaPipeFaceSource (478 + 52 blendshapes, default)
                GnmGlrFaceSource (729 + uncertainty, fp16 asset,
                CPU-XNNPACK / GPU / NNAPI delegate selection)
                MicAudioSource (16 kHz) + AudioFeatures (energy VAD with
                adaptive noise floor, autocorr F0, spectral centroid,
                MFCC 1–12, pure Kotlin, unit-tested)
L2  l2/         geometry / face / audio / fusion derived signals:
                canonical coordinates, head pose, gaze, strain,
                Voronoi, contours, symmetry; AlignmentReport per
                fused result, skew beyond tolerance degrades confidence
    solver/     GlrExpressionSolver: Kotlin port of the harness ALS
                solver (similarity ↔ ridge expression, 350 free dims,
                variance-weighted, warm start); basis asset 1.0 MB
                (729-point subset, int16-quantized, build-generated
                from SHA-pinned upstream, not in git)
L3  emotion/    WindowedEmotionEngine: face trailing 3 s mean+peak,
                audio 2.5 s speech segment (VAD-gated, face-only when
                no speech), log-linear late fusion w=0.5,
                reliability modulation, progressive cold start
    speech/     VoiceEmotionEngine (SER, arousal-primary)
    core/       Settings (GPU/delegate, backend, precision),
                module/MimicModule registry for future apps
    ui/         Compose four screens + overlay rendering
```

Windowing, calibration, and fusion are app-layer policy, never base.
Identity coefficients never leave the solver. Timestamps: camera
sensor timestamp + exposure midpoint, `AudioRecord.getTimestamp()`
frame-position mapping with drift estimation, three sources unified
to elapsed-realtime with measured (not assumed-zero) offsets.
Design: [docs/engineering-design-l2-sync.md](docs/engineering-design-l2-sync.md),
[docs/api-layers.md](docs/api-layers.md),
[docs/architecture.md](docs/architecture.md).

## Shipped classifier

Phase-2 configuration exported into the app: GNM HGB + blendshape HGB
(150 iter × 6 classes each) + audio logreg + population neutral
defaults in one 0.8 MB binary asset, pure-Kotlin tree traversal;
export verified against sklearn (max probability difference 0.0 over
902 validation clips, reproducing fused 76.1% / 74.3%). Dual
enrolled/population models are selected by enrollment state after the
live-bias fix (asset v2); audio model retrained on the exact app
streaming estimator. Training data CREMA-D only — license-clean,
ODbL attribution in NOTICE. Live on-device accuracy is unmeasured;
the 76.1% figure is the offline frozen-validation number.

## Benchmark mode and delegate reality

Benchmark records a session (not video): backend, requested vs actual
delegate, precision, frames, overall/sustained fps, latency
mean/p50/p95/max, 10 s bucket fps sequence, thermal status samples,
throttle ratio, ≥10 fps verdict — retained on screen after Stop and
written to the debug log.

Measured on Fold8 so far: MediaPipe ~25–30 fps; GNM GLR CPU-XNNPACK
7.8–8.5 fps (below gate). GPU was initially never attempted — a
TFLite `CompatibilityList` allowlist check rejected the new device as
`gpu-unsupported`; the pre-check is removed, the delegate is now
created for real and only a genuine init exception falls back, with
the exception recorded. NNAPI (NPU) is selectable; whether the driver
partitions GLR onto the NPU is judged by fps change, not by delegate
activation. GPU/NNAPI sustained verdicts are pending device logs.
Heterogeneous simulation (relative): delegate speedup is the only
large lever; frame reuse is the strongest software lever but needs a
staleness/accuracy experiment before adoption.

![Heterogeneous simulation](results/hetero-sim/hetero_sim.png)

## Debug log: designed for field diagnosis

Schema v2, JSONL, structured lifecycle events — built after a field
log could not answer "which build, when was calibration, where are
the session boundaries":

- Every event: monotonic `seq`, `session_id`, timestamps,
  `schema_version`, `build_id` (git commit + build time baked via
  BuildConfig; versionCode monotonic, versionName carries the commit).
- Lifecycle pairs: `app_start/app_end` (incl. calibration-file state,
  previous-session-closed flag), `calibration_start/end` (+
  `calibration_rejected` for old/corrupt enrollment),
  `live_session_start/end` (backend, requested vs actual delegate,
  overlay, aggregates), `benchmark_start/end`,
  `backend_switch`, `delegate_change`, `delegate_fallback` (with
  reason), `model_load`, `overlay_change`, `log_cleared`,
  `export_header` with coverage (seq/time range, session ids,
  type counts).
- **Collection gate** (user-designed flow): Settings/Benchmark
  **Start collecting** → operate across tabs → **Stop & export**
  downloads only that segment; nothing is recorded outside a segment;
  live elapsed/event-count indicator; unmatched segment resumes after
  process death; clear refused while collecting.
- Privacy contract: measurements and aggregates only — no frames,
  audio, landmarks, calibration values, or identity data.
  Schema: [docs/debug-log.md](docs/debug-log.md).

## Crash capture and startup guard

Field failure: crash, then the app would not open. Mechanism:
persisted GNM GLR + GPU delegate restarts immediately in Live
composition, so a native delegate crash repeats every launch — the
app locks itself out; non-atomic calibration writes and half-appended
logs were additional startup risks.

- `UncaughtExceptionHandler` installed before any risky init persists
  a crash event (thread, exception, capped stack, build, last
  lifecycle events, fsync, bypassing the collection gate); imported
  next launch with `previous_crash_*` summary in
  app_start/collection_start/export_header; always merged into exports.
- Native crashes are uncatchable from Java: fsynced breadcrumb events
  precede delegate/interpreter create/close, so the last breadcrumb
  names the step that died.
- StartupGuard: in-progress marker committed before composition,
  cleared after 10 s stable; an unstable launch resets backend/delegate
  to MediaPipe + CPU; a second consecutive unstable launch quarantines
  calibration/debug-log by rename (never deletes). Calibration is
  validated every launch and saved atomically (tmp + rename); log
  lines are sanitized; Settings getters are corruption-safe.
- Recovery is: reopen the app (safe mode if needed), export the log,
  send it. Manual fallback: clear app data (loses calibration,
  settings, log) or reinstall.

## Build and dev system

- Stack: AGP 8.7.3, Kotlin 2.0.21, Compose BOM 2024.12.01,
  CameraX 1.4.2, MediaPipe tasks-vision 0.10.14, TFLite 2.16.1,
  compileSdk 35, minSdk 28, JDK 17.
- GitHub Actions is **not** used (quota). Builds, unit tests, and the
  research harness run on one dev host (pop-os, CI-runner-first:
  check load before heavy work, never modify runners), forming a
  complete dev system: `~/mimic-build` + `~/mimic-harness` (own venv).
  Every resource the project occupies there is recorded with its
  restore method in [docs/pop-os-resources.md](docs/pop-os-resources.md).
- Model assets are build-generated/fetched at pinned SHA-256, never
  committed: `face_landmarker.task`, GLR fp32 → fp16 (16.8 MB,
  generated by flatbuffer weight surgery, byte-verified),
  `gnm_solver.bin` (1.0 MB), phase-2 classifier asset.
- Commits carry DCO sign-off; lint + unit tests + assembleDebug must
  be green on the dev host before "done" is claimed.

## Known engineering gaps

- GLR delegate verdict (GPU/NNAPI sustained fps + thermal) pending
  device benchmark logs; GLR stays optional, MediaPipe default.
- Live streaming features approximate harness whole-clip features;
  live-parity export of phase-2 pair-2 gains (rich audio functionals,
  dynamics blocks) is the next engineering pair.
- Solver construction (Gram + Cholesky) is a one-time ~90M-op cost;
  backend switch may pause briefly.
- No signed release, no store distribution; debug APK only.
  Signing-key custody must be planned before the first release.
