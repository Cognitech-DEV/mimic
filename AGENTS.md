# AGENTS.md — Mimic project rules

For AI agents and contributors working in this repository. These rules
were derived from project decisions through 2026-12-23; the reasoning
is in `results/DECISIONS.md`.

## What this project is

Open-source (MIT since 2026-12-26; earlier versions Apache 2.0,
grant irrevocable for those versions) research project by Cognitech:
experiments, plots and decision records are kept for later paper
writing. Direction revised 2026-12-26 (docs/research-direction.md
governs): the target is the expression representation, not a product;
Android is frozen until a representation wins offline (Phase 5 gate).
No avatar. GNM Head is a parametric generative prior; camera
perception is the GNM Prediction chain (GLR -> GMR -> Fitter ->
OpenXR Mapper), and phase 1's edge-only subset of it is the baseline
arm, not the definition of GNM in this project.

## Architecture (decision 2026-12-23)

- Perception base, application-independent:
  camera -> `FacePerceptionSource`, mic 16 kHz ->
  `AudioPerceptionSource`, plus `TimelineBuffer` ring buffers.
- Apps consume base interfaces only: (1) emotion recognition,
  (2) lip reading, (3) future modules via `core.module.MimicModule`.
  Apps must not depend on a concrete backend or each other.
- FaceLandmarker is MediaPipe, not GNM. MediaPipe (478 landmarks,
  52 blendshapes) is the current face backend; GNM Prediction GLR
  edge_xxs (729 dense landmarks + uncertainty) is a candidate second
  backend behind the same interface, benchmark-gated: sustained
  >=10 fps on a mid-range phone, else keyframe-only or dropped.
- L1/L2/L3 layers (decision 2026-12-23, catalog docs/api-layers.md):
  L1 raw measurements, L2 derived signals (backend-independent
  semantics), L3 apps. Both L1 and L2 stay open to apps; L2 is
  additive, never a mandatory gateway. Derive once in L2 when two
  apps need a signal; encapsulate only if reused by >=2 apps, hides
  backend variance, and semantics are stable. L2 interfaces are
  provisional until a second backend implementation validates them.
  Identity coefficients (253) are solver-internal, never API; emotion
  estimates are L3 outputs, not derived measurements.
- Timing (decision 2026-12-23): every L1/L2 signal carries
  SignalTiming (capture interval, production time, sequence, clock
  domain). Never stamp arrival time as capture time; never assume
  cross-stream alignment — report measured skew (AlignmentReport)
  and degrade confidence beyond tolerance.
- Windowing, calibration and fusion are app-layer policy, never base.
  Emotion defaults from experiments: face trailing 3 s window, audio
  last 4 s of voiced frames (VAD-aligned, never blind trailing),
  250 ms decision stride, late fusion, reliability-modulated weights,
  progressive cold start.
- GNM stack (revised 2026-12-26, supersedes minimal-stack rule):
  offline research may use the full Prediction stack (GLR vit_large,
  GMR, JAX Fitter, OpenXR Mapper, Semantic Sampler), on Colab for
  heavy batch runs; corpora are downloaded inside Colab from source,
  never uploaded from local copies, and only derived coefficients /
  aggregate metrics return. Identity coefficients are estimated
  solver-internally (shared per person) and never exposed; not
  exposing identity must not be conflated with not estimating it.
  Raw 383 PCA coefficients are not semantic features: read out
  through OpenXR 68 or justify the exception per experiment.

## Research discipline

- Every experiment lands in `results/<topic>/`: plot PNG, data CSV,
  short README with method and findings. Append the why/decision/
  conclusion to `results/DECISIONS.md`. Scripts go in `harness/`
  and must run from a fresh clone (relative paths, run from
  `harness/`; no absolute local paths).
- Evaluation before features: closed-loop harness on labeled data
  first. Speaker/actor-disjoint splits only (leave-one-actor-out);
  random splits and full-corpus normalization leak identity.
- Report acted-corpus numbers as relative baselines, never as
  real-world accuracy. State sample size, split, and caveats.
- Calibration and classifier are designed together; per-person
  adaptive baselines, percentile (not mean) baseline, per-feature
  convergence. Gate baseline learning on voice arousal + feature
  stability, not on the uncalibrated face estimate.
- Quantization claims require measured deviation vs the fp32
  reference (mean/p95/max), model size, and latency with hardware
  stated. Desktop latency never extrapolates to phones.

## Data and licensing

- Licence provenance (Kiji, 2026-12-26 revised; docs/license-policy.md):
  open-source, non-commercial intent; code MIT, weights inherit
  upstream data/base licences, labelled per file. Tier A/B are
  provenance labels, not a training ban. Raw data/derived fixtures
  never committed. Unverified licence = not downloaded, not used.
- Every training run publishes weights + model card in `weights/`
  in the same commit as its results (redistribution check is the
  only gate; >50 MB via Git LFS or card-only). Upstream base models
  (`*.tflite`, `*.task`, `*.npz`) are never committed: fetch at
  build time from the official source with pinned SHA-256
  verification (MediaPipe model, GLR).
- fp8 has no LiteRT Android runtime path; simulation only.

## Privacy

- Camera frames and audio are processed on-device, never stored or
  uploaded. No account, no telemetry, no network calls without prior
  discussion. Minimal permissions (CAMERA, RECORD_AUDIO).
- Identity/voiceprint data is biometric-sensitive: normalization
  baseline use only, never identification.
- Emotion output is always a probabilistic estimate with confidence,
  never ground truth about a person.

## Development environment (Kiji, 2026-12-24)

- pop-os is the development/build/harness host: Android builds
  (Gradle/JDK/SDK under `~/mimic-build`) and the research harness
  (`~/mimic-harness`, own `.venv`: mediapipe, scikit-learn, librosa,
  ai-edge-litert, flatbuffers) both run there, forming one complete
  dev system. GitHub Actions is not used (quota; Kiji 2026-12-23) —
  build/test verification happens on pop-os.
- pop-os is a GitHub CI runner first: check load and active runner
  jobs before heavy work, defer builds/tests under CI load, never
  modify the runners. Light work (sync, downloads) anytime.
- Harness data (RAVDESS `data/`, CREMA-D `crema-d/`, derived
  fixtures/sequences) lives only on the dev host, synced by rsync,
  never committed (RAVDESS CC BY-NC-SA evaluation-only; CREMA-D raw
  data not redistributed). Aggregate metrics go to `results/`.
- Harness scripts use paths relative to the script location, so the
  same tree runs on any host. MediaPipe python may need
  `LD_LIBRARY_PATH=<harness>/egl-libs/usr/lib/x86_64-linux-gnu`.

## Engineering

- Commits: DCO sign-off (`git commit -s`). Build must be green
  (lint + unit tests + assembleDebug, on pop-os) before claiming
  done; verify the run, do not assume.
- Pure logic (features, fusion, buffers) stays Android-free and
  unit-tested. New base implementations validate the interface with
  a second real implementation before generalizing further.
- No telemetry/analytics/network dependencies without discussion.
- Release signing key custody is planned before the first signed
  release; key loss means installed users cannot update.
- Keep docs in sync in the same commit as the decision:
  `docs/architecture.md`, `docs/engineering-plan.md`, `ROADMAP.md`,
  `README.md`, `results/DECISIONS.md`.

## AI research rule (Kiji, 2026-12-23)
- Experiment group ends below target -> enter the loop in
  docs/research-plan.md: diagnose, >=3 hypotheses from different
  families, matrix cells, cheapest first, Pareto gate, archive
  negatives. Two loops <1 pt total -> escalate with evidence.
- Every cell reports all result dimensions (accuracy, speed, cost,
  robustness, latency-to-accuracy); bookkeeping logic Lean-verified
  in verification/.
- Every experiment-group result is shared with Kiji when the group
  finishes (matrix update + plot + verdict vs target), not batched
  silently into the repo (Kiji, 2026-12-23).
- Fusion is mandatory in every experiment group: report face-only,
  audio-only and fused (log-linear, weight sweep) — a face-only
  number alone is incomplete (Kiji, 2026-12-23).
- Research/calibration data and validation data stay separate:
  develop and tune on RAVDESS, validate frozen configurations on
  CREMA-D held-out (results/cross-corpus/). Every adopted
  configuration gets a cross-corpus number before it is claimed.
  Cross-corpus gap is reported alongside LOAO, never hidden.
- The AI research alternates academic and engineering groups;
  final goal (revised 2026-12-26) is an identity-invariant,
  semantically interpretable expression representation that wins on
  population and cross-corpus metrics; speed re-enters only at the
  Phase 5 distillation/deployment gate.
- Decide adoption/direction only after an academic+engineering
  pair both complete; never after one side alone (2026-12-23).
