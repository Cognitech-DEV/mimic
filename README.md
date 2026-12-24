# Mimic

Open-source, on-device Android perception app **and** research project:
expression recognition and emotion estimation from the front camera and
microphone, with extensible module interfaces. GNM (Google's
[Generative aNthropometric Model](https://github.com/google/GNM)) is the
expression-representation layer — there is no avatar.

Mimic is a [Cognitech](https://github.com/Cognitech-DEV) open-source
asset, Apache 2.0 end to end. It is not an official Google or GNM
product.

- **Engineering results** (app, UI, benchmark, debug log, crash guard):
  [ENGINEERING.md](ENGINEERING.md)
- **How the research improves itself** (alternating academic/engineering
  pairs, dual-number target, experiment matrix):
  [docs/self-improvement.md](docs/self-improvement.md)
- **Raw evidence**: [`results/`](results/) — every experiment group with
  plot, data, and verdict; process reasoning in
  [`results/DECISIONS.md`](results/DECISIONS.md).

## Headline result

License-clean emotion recognition (face + voice, 6 classes) trained
**only on CREMA-D** (ODbL/DbCL, redistributable with attribution), so
the shipped weights can actually be distributed under Apache 2.0:

| Configuration | Dev | Validation | Gap |
|---|---|---|---|
| GNM path, fused (phase-2 pair 1, main) | 78.3% | **76.1%** | −2.2pt |
| Blendshape path, fused (main) | 78.0% | 74.3% | −3.7pt |
| + rich audio + face dynamics (phase-2 pair 2) | 83.6% | 80.6%* | — |

Protocol: train actors 1001–1080 (6,540 clips), validation actors
1081–1091 (902 clips) frozen, zero tuning, fusion weight w=0.5 frozen;
dev = 5-fold actor-grouped CV inside the train pool.
\* Pair-2 validation actors were already consumed by pair 1, so 80.6%
is a secondary check (val\*), **not** a zero-tuning claim; certifying
≥80% needs a fresh-actor corpus. All numbers are acted-emotion
relative baselines, not real-world accuracy. Details:
[`results/phase2-pair1/`](results/phase2-pair1/),
[`results/phase2-pair2/`](results/phase2-pair2/).

![Experiment evolution](results/experiment-matrix/experiment_evolution.png)

## What we did, and what we concluded

The project ran as alternating academic/engineering experiment pairs
(2026-12-22 → ), each group reporting face-only / audio-only / fused
accuracy plus speed, cost, and robustness, adopted only after both
sides of a pair completed. The full loop is documented in
[docs/self-improvement.md](docs/self-improvement.md); the short version:

### 1. Perception base first, apps on top

Camera → face stream and mic (16 kHz) → audio stream form an
application-independent L1 perception base; L2 derived signals (head
pose, gaze, action units, strain/Voronoi/contour geometry, prosody)
and L3 apps (emotion, lip reading, future modules) consume L1, L2, or
both. Two face backends sit behind one interface: MediaPipe Face
Landmarker (478 landmarks + 52 blendshapes, default) and GNM GLR
`edge_xxs` (729 dense landmarks + per-point uncertainty, optional).
Every signal carries capture timestamps; cross-stream alignment skew
is measured and reported, never assumed.
Catalog: [docs/api-layers.md](docs/api-layers.md).

![L1/L2 layer visualization on CREMA-D](results/layer-viz-cremad/overview.png)

### 2. GNM as expression representation, solved by least squares

GLR landmarks are fit to the GNM shape model by alternating least
squares (2D similarity transform ↔ ridge-regularized expression
coefficients, variance-weighted, tongue/iris dimensions locked,
warm-started): reprojection error 10.7px on RAVDESS / 5.7px on
CREMA-D, ~3.4 ms/frame warm on host CPU. Identity (253 dims) stays
solver-internal; the 383-dim expression coefficients are the feature
space. Expression features beat blendshapes where it matters — FEAR
recall 28/64 vs 1/64 in the first 3-frame comparison — because
identity and expression are separated.

![GLR expression solver](results/glr-solver/glr_solver.png)

### 3. Voice is emotion, not transcription; fusion is mandatory

The voice module is speech emotion recognition (prosody: F0, energy,
rate, voice quality), arousal-primary and valence-auxiliary, fused
with the face path by reliability-modulated log-linear pooling.
Sliding-window sweep: face trailing 3 s (mean+peak) × audio last 4 s
of voiced frames (VAD-aligned) was the best late-fusion operating
point; window length costs decision latency, not compute, with
incremental rolling statistics.

![Window and fusion sweep](results/window-fusion/window_experiments.png)

### 4. The dual-number target caught a fake 80%

Phase 1 optimized on RAVDESS (8 actors, 480 clips, leave-one-actor-out)
and reached dev 80.6% — which frozen validation on held-out CREMA-D
actors exposed as **39.0%** (gap −41.6pt). Conclusion: single-corpus
dev accuracy is not accuracy. Since then every claim reports dev
**and** validation, validation actors are consumed per round and
never reused for tuning, and the target became dual
(dev ≥ 80% **and** gap ≤ 15pt), later re-aimed at what can ship:
**license-clean validation ≥ 75%**.

![Cross-corpus validation](results/cross-corpus/cremad_validation.png)

### 5. Data scale and domain match were the levers, not model tricks

- Multi-corpus training closed the gap: −41.6pt → −5.1pt,
  validation 39.0% → 69.1%; audio validation 24.4% → 53.0% proved
  the audio collapse was a training-data problem, not a feature
  problem.
- Full CREMA-D training (80 actors, 6,540 clips) reached the clean
  target: fused validation **76.1%** (GNM) with gap −2.2pt.
- Richer audio functionals (161-dim eGeMAPS-style) lifted audio dev
  56.4% → 64.4%; face temporal-dynamics features lifted face dev
  70.6% → 74.5% once data scale made them signal instead of
  selection noise. FEAR remains the binding class on every modality
  (fused recall ~50–55% on validation actors).
- Model family was second-order: LightGBM ≈ HistGradientBoosting ≥
  XGBoost on validation (~1pt differences); per-actor neutral
  calibration and per-speaker audio normalization were worth more
  than any classifier swap.

![Phase-2 pair 2 evolution](results/phase2-pair2/experiment_evolution_phase2_pair2.png)

### 6. Licensing is a design constraint, discovered late

RAVDESS (CC BY-NC-SA) weights cannot ship in an Apache-2.0 package —
the shipped clean weights initially cost −9.1pt vs the research
optimum (60.0% face-only on fresh actors). Phase 2 therefore trains
only on license-clean data (CREMA-D, ODbL/DbCL); RAVDESS remains a
local evaluation reference, aggregate metrics only, never committed.

![Shipped-weights validation](results/shipped-weights/shipped_weights.png)

### 7. Speed: MediaPipe is real-time, GNM is delegate-bound

MediaPipe path: 28.5 ms/frame host CPU, ~25–30 fps on a Galaxy
Z Fold8. GNM GLR: fp16 weight-only quantization halves the model
(33.4 → 16.8 MB) at 0.03px mean landmark deviation (int8 per-channel
at 1.26px mean deviation was rejected); XNNPACK gives ~4× median
latency on desktop ratios; on-device GLR measured 7.8–8.5 fps on the
CPU path, below the ≥10 fps gate — GPU/NNAPI delegate verdicts are
pending device benchmark logs. Input downscaling is not deployable
(GLR's learned pooling tokenizer breaks under plain resize; flatbuffer
surgery deviates 10.3px). Heterogeneous scheduling simulation
(relative numbers) says the GLR delegate speedup is the only large
lever; custom kernels are not supported by the model.

![GLR precision benchmark](results/glr-precision/glr_precision_benchmark.png)

![Heterogeneous architecture simulation (relative)](results/hetero-sim/hetero_sim.png)

### 8. Live protocol parity is its own experiment

The first on-device log showed FEAR/SAD monopoly and NEUTRAL ≈ 0:
the audio model had been trained on whole-clip librosa features but
was fed a streaming estimator over a blind trailing window including
silence, calibration state was mismatched, and GLR input was squashed
instead of center-cropped. Reproducing the live protocol in the
harness (fused 18.8–21.0%, matching the device) and fixing each factor
recovered enrolled fused 75.1% (GNM) in protocol simulation.
On-device live accuracy is still unmeasured — acted-corpus simulation
only. [`results/live-bias/`](results/live-bias/)

![Live bias fix](results/live-bias/live_bias.png)

### Negative results kept on record

ROI tight crop (input distribution shift), keyframe selection
(dominated by the cheap path), 3,447-dim full dynamics at n=480
(selection picks noise), shape-only audio features, int8 GLR,
GLR input downscaling — each archived with mechanism in
[`results/DECISIONS.md`](results/DECISIONS.md) so they are not
re-tried blindly.

## System compass

End-to-end streaming evaluation (cold start → steady state, modality
dropout) is the regression compass: every change must move at least
one compass metric without regressing the others.

![System evaluation](results/system-eval/system_eval.png)

## Architecture in one screen

```
camera 30fps ─► FacePerceptionSource ─┬─ MediaPipe (default): 478 pts + 52 blendshapes
                                      └─ GNM GLR (optional): 729 pts + uncertainty
                                             └─ ALS solver ─► 383 expression coefficients
mic 16kHz ────► AudioPerceptionSource ── VAD + frame features (F0/energy/MFCC)
L2 derived: head pose / gaze / AU / strain / Voronoi (face-boundary clipped)
            / contours / symmetry — timestamped, alignment-reported
L3 apps: emotion (face+audio late fusion) / lip reading / future modules
UI: Live (overlay dropdown, 6 modes) / Benchmark / Calibrate / Settings
```

Engineering detail, screenshots, benchmark and debug-log design:
[ENGINEERING.md](ENGINEERING.md).

## Building

Requirements: JDK 17, Android SDK 35, Gradle ≥ 8.9 (wrapper jar not yet
committed):

```bash
gradle :app:assembleDebug
```

GitHub Actions is not used (quota); builds and the research harness run
on the project's dev host — see [AGENTS.md](AGENTS.md) and the resource
ledger [docs/pop-os-resources.md](docs/pop-os-resources.md). Model
assets are not stored in git: they are fetched/generated at build time
from upstream sources at pinned SHA-256 (MediaPipe face landmarker,
GLR fp32 → fp16, GNM solver basis subset, phase-2 classifier asset);
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Privacy

All processing is on-device. Permissions: CAMERA, RECORD_AUDIO. No
account, no telemetry, no network calls. Camera frames and audio are
never stored or uploaded; calibration baselines stay on the device and
are used for normalization only, never identification. Emotion output
is a probabilistic estimate with confidence, not a diagnosis. The
debug log records measurements and aggregates only — no frames, audio,
landmarks, or identity data ([docs/debug-log.md](docs/debug-log.md),
[docs/privacy.md](docs/privacy.md)).

## Contributing

Contributions welcome under the Developer Certificate of Origin (DCO);
see [CONTRIBUTING.md](CONTRIBUTING.md). Research discipline (experiment
matrix, dual numbers, fusion three-numbers, pair-completion decisions)
is in [AGENTS.md](AGENTS.md) and
[docs/self-improvement.md](docs/self-improvement.md).

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). CREMA-D-derived
classifier weights are distributed under ODbL/DbCL terms with
attribution in NOTICE; RAVDESS is evaluation-only and no RAVDESS data
or weights are included.
