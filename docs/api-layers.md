# L1 / L2 API layers

Status: architecture decision 2026-12-23 (see `results/DECISIONS.md`).
This catalog records what each layer can provide today and the
provisional API prototypes for derived signals. It is a contract
inventory, not a delivery schedule: gated items ship only when their
gate passes.

Legend: ✅ implemented · 🟡 feasible now (signals exist, small work) ·
🔵 gated (solver / device benchmark / validation) · ⛔ not observable
or excluded by policy.

## Layer definitions and principles

```
L1 perception base   raw measurement streams, backend-specific semantics
L2 derived signals   backend-independent semantics, one estimator per backend
L3 apps              emotion / lip reading / micro-expression / future modules
```

1. **Both layers are open.** L2 is an additive derived layer, not a
   mandatory gateway. Apps consume L1, L2, or both as needed; raw
   information is never hidden (research ablations need L1 access).
2. **One timeline.** L2 signals share L1 timestamps and the
   `TimelineBuffer` mechanism, so an app can fuse both layers at one
   decision stride.
3. **Capability negotiation covers both layers.** An app declares its
   dependencies (backend parameter set, signal availability) and
   degrades explicitly; nothing is silently assumed. Example: a
   classifier trained on 52 blendshapes does not transfer to the
   383-dim GNM expression space.
4. **Derive once.** When two apps need the same derived signal, it is
   promoted to L2 with one implementation; duplicate derivations with
   divergent semantics are not allowed.
5. **Provisional until validated twice.** An L2 interface starts as a
   minimal provisional contract and freezes only after a second
   backend implementation validates it (project rule).
6. **Encapsulation criteria.** A signal enters L2 only if it is reused
   by at least two apps, hides backend variance, and has stable
   semantics. Otherwise it stays inside the app.

Every L2 signal carries a common header: timing (below), `confidence`
(0..1), and `sourceId` (which backend/estimator produced it).
Coordinate frames are fixed in the interface contract.

## Timing and synchronization (decision 2026-12-23)

Timestamps are a correctness contract, not metadata. A system that
cannot state how its signals align in time is not usable for lip
reading, AV synchrony, or micro-expression work.

- Every L1/L2 signal carries `SignalTiming(captureStartNs,
  captureEndNs, producedAtNs, sequence, captureClock, producedClock)`
  (`base/SignalTiming.kt`). Capture is an interval (camera exposure,
  audio frame span) on a monotonic clock, never wall clock, and is
  never replaced by arrival/production time.
- Clock domains are explicit (`ELAPSED_REALTIME`, `SENSOR_MONOTONIC`,
  `AUDIO_MONOTONIC`). Production latency is defined only within one
  domain; cross-domain values are reported as unknown, not faked.
- Camera capture time comes from the sensor timestamp
  (`ImageInfo.timestamp`), audio frame end from
  `AudioRecord.getTimestamp(TIMEBASE_MONOTONIC)` mapped by frame
  position; the audio frame covers the preceding 32 ms.
- Windowed L2 signals declare the input interval actually used and
  the decision time. Multi-input L2 signals emit an
  `AlignmentReport`: per-stream measured skew, worst skew, and
  whether all inputs were inside tolerance. Skew beyond tolerance
  degrades confidence; alignment is never assumed zero.
- Aligned queries (`alignAt`, NEAREST or HOLD_LAST policies) return
  the sample plus its measured skew, or nothing outside tolerance.
- Per-stream `SyncHealth` (median interval, jitter, dropped estimate
  from sequence gaps, mean latency) is observable for benchmark
  gates and reliability weighting.
- Known limitation: sensor/audio clock offset against
  elapsed-realtime is device-dependent and not yet calibrated;
  cross-stream skew figures are therefore estimates until the
  on-device offset calibration lands. Sequence gaps and jitter are
  exact regardless.

## L1 face measurement (`FacePerceptionSource`)

Stream type `FaceObservation(timestampMs, landmarks, blendshapes,
transformationMatrix)`; capabilities declared via
`FaceSourceCapabilities(sourceId, landmarkCount, expressionParamSet,
hasLandmarkUncertainty)`.

### MediaPipe backend ✅ (current)

| Signal | Spec | Status |
|---|---|---|
| landmarks | 478 normalized xyz, incl. 10 iris points (center + 4 contour per eye) | ✅ |
| blendshapes | 52 channels 0..1 (groups below) | ✅ |
| transformationMatrix | 4x4 head-pose matrix; field defined, output not yet enabled (always null) | 🟡 enable flag |
| inference time | `SignalTiming` capture/production timestamps on every observation; latency derived within a clock domain | ✅ |
| frame rate | CameraX latest-frame backpressure; device/delegate dependent | ✅ (device numbers pending) |

52 blendshape groups: `_neutral` (1); brow (5: browDown L/R,
browInnerUp, browOuterUp L/R); cheek (3: cheekPuff, cheekSquint L/R);
eye (14: eyeBlink L/R, eyeLook Down/In/Out/Up L/R, eyeSquint L/R,
eyeWide L/R); jaw (4: jawForward/Left/Open/Right); mouth (23:
mouthClose, mouthDimple L/R, mouthFrown L/R, mouthFunnel,
mouthLeft/Right, mouthLowerDown L/R, mouthPress L/R, mouthPucker,
mouthRollLower/Upper, mouthShrugLower/Upper, mouthSmile L/R,
mouthStretch L/R, mouthUpperUp L/R); nose (2: noseSneer L/R).

### GNM GLR backend ✅ skeleton / 🔵 device-gated

| Signal | Spec | Status |
|---|---|---|
| landmarks | 729 2D points, normalized xy; region distribution below | ✅ synchronous inference wired |
| uncertainty | per-point variance in the dedicated `uncertainties` field (formalized 2026-12-23; never encoded into coordinates) | ✅ |
| precision | fp32/fp16/int8 runtime switch, fp16 default; GPU toggle default off | ✅ |
| blendshapes | empty map until expression fitting lands | 🔵 |
| head pose | no direct output; from solver fitting | 🔵 |
| device fps/thermals | unverified; gate is sustained >=10 fps mid-range | 🔵 |

729-point region distribution (measured from GLR metadata landmark
indices × GNM vertex groups; regions overlap): orbital 120 (60/side);
iris ring 16 (8/eye, indices 291-298 and 647-654, ring radius
~5.5 mm on the template); brow 35; infraorbital 18; nose 52;
upper-lip region 45 / lower-lip region 48 (lip points proper 35/37);
forehead 26; cheek 30; zygomatic 20; ears 30; temple 14; parotid 18;
chin 10; teeth 22 (11/11); tongue 66. No pupil center/diameter
points ⛔; no semantic eye-corner definition (to be self-calibrated) 🟡.

## L1 audio measurement (`AudioPerceptionSource`) ✅

`AudioFrame` at 16 kHz mono, 512-sample frames (32 ms); raw audio
never leaves `MicAudioSource`: `voiced` (energy VAD, adaptive noise
floor +12 dB), `logF0` (autocorrelation, valid when voiced),
`logEnergy`, `spectralCentroidHz`, `mfcc` 1..12, `quality`
(0..1 SNR estimate). The noise floor is internal state, not exposed 🟡.

## L1 timeline ✅

`TimelineBuffer<T>`: ring buffer with trailing-window queries
`window(endMs, windowMs)`. Window length is app policy (emotion:
face 3 s / audio 4 s voiced / 250 ms stride).

## L2 derived signal catalog

### HeadPose 🟡/🔵

Type exists: `HeadPose(qx,qy,qz,qw, tx,ty,tz)` (unit quaternion +
translation in meters). MediaPipe: convert transformation matrix
once enabled 🟡. GLR: solver output 🔵. Consumers: world-frame gaze,
reliability (frontality), lip-reading normalization.

### GazeEstimate 🟡 MediaPipe / 🔵 GLR

```kotlin
data class GazeEstimate(
    val timestampMs: Long,
    val yawRad: Float,      // head frame, positive = left
    val pitchRad: Float,    // head frame, positive = up
    val confidence: Float,
    val calibrated: Boolean,
    val sourceId: String,
    // Screen gaze point is a separate optional type: it needs camera
    // intrinsics, screen geometry and per-person calibration.
)
```

MediaPipe estimator: iris center relative to eye corners fused with
the 8 eyeLook channels 🟡. GLR estimator: iris-ring centroid relative
to orbital points (ring-following behavior unverified) or solver
eyeball joints 🔵. Expected accuracy: direction classification
reliable; continuous angle a few degrees, improved by per-person
calibration (kappa angle). Pupil diameter ⛔ on both backends.

### EyeState and blink events 🟡

Continuous eye openness per eye (EAR or inverted eyeBlink) plus
blink events (onset/offset, duration, rate) as an event stream.
MediaPipe: eyeBlink L/R 🟡. GLR: orbital point vertical extent 🟡.
Consumers: emotion context, AU43/45, fatigue-class apps.

### ActionUnits 🔵 (mapping to be validated)

FACS AU subset first (~15 emotion-relevant: AU1/2/4/5/6/7/9/10/12/
14/15/17/20/23/25/26/43), intensity 0..1. MediaPipe estimator:
52 blendshapes -> AU mapping (blendshapes are FACS-inspired; mapping
table needs harness validation) 🟡. GLR estimator: 383 expression
parameters / region strain -> AU 🔵. Consumers: emotion
(backend-independent primary feature), micro-expression.

### ExpressionCoefficients (383) 🔵

Types exist: `ExpressionFrame(timestampMs, coefficients[383],
headPose)`, coefficients nominally [-3,3], tongue (32) and iris (1)
dimensions locked to zero; `ExpressionSolver.calibrateNeutral()` /
`solve()` interface exists, implementation pending. Proposed
companion channel: fit residual (raw landmark displacement minus
fitted result), where micro-expression signal may live.
Classification: solver output is L2 derived, not L1 raw measurement
(proposed, see open questions).

### RegionStrain 🔵 (GLR-differentiating)

729-point displacement -> per-region strain (compression/stretch/
shear), uncertainty-weighted. MediaPipe has no equivalent semantics
(a coarse 478-point version is possible; capabilities must
distinguish). Consumers: micro-expression spotting, AU estimation.

### MouthKinematics 🟡

Lip aperture, mouth-corner position/velocity, jaw opening/offset as
frame-level sequences. MediaPipe: lip landmarks + jaw/mouth channels
🟡. GLR: 93 lip-region points, denser 🟡 (device frame-rate gated
🔵). Consumers: lip reading (primary input), emotion, speaking
detection.

### VoiceProsody 🟡

Window aggregates over L1 audio: F0 mean/range/slope, energy
dynamics, voiced ratio, pause rate, speaking-rate proxy. Feature
shape validated in harness experiments. Consumers: voice emotion
input layer, turn-taking.

### VoicedSegments 🟡

VAD segment event stream (onset/offset, duration). Consumers:
fusion alignment (4 s voiced window), speaking/silence state.

### SignalQuality 🟡

Face: visibility, frontality from pose, aggregated landmark
uncertainty (GLR), calibration convergence. Audio: window-level
aggregate of L1 quality. Consumer: fusion reliability weights,
formalizing the current reliability modulation.

### PersonalBaseline service 🔵 (designed, not implemented)

Per-person neutral baseline (percentile, not mean), per-feature
convergence, progressive cold start. Baseline learning is gated on
voice arousal + feature stability, never on the uncalibrated face
estimate itself. Shape: a service, not a stream; apps query
`baseline(feature)` / `convergence(feature)`. Consumers: emotion,
AU, micro-expression (a FACS requirement).

### MicroExpressionEvents ⛔ deferred (exploration only)

Spotting events (onset/apex/offset + AU pattern + confidence).
Gated on 60/120 fps capture, GLR device frame rate, landmark jitter
noise floor, fp16 precision. Recorded as exploration in
`results/DECISIONS.md`; not an API commitment.

### Geometric/topological family

- **CanonicalLandmarks** 🟡: Procrustes-aligned, pose/scale-invariant
  landmark coordinates. Foundation for most downstream features;
  highest priority in this family.
- **FaceGeometry** 🟡: bounding box, face scale/distance estimate,
  frontality.
- **DelaunayStrain** 🔵: fixed template-topology triangulation,
  per-triangle strain tensor + area-change rate. More stable as a
  feature than per-frame Voronoi (topology does not flip); GLR 729
  points + GNM mesh topology fit naturally, MediaPipe 478 a coarse
  version.
- **VoronoiCells** 🟡/🔵: landmark Voronoi tessellation; cell
  area/perimeter/adjacency. Area-change rate approximates local
  expansion/compression (scalar strain). Compute in canonical or
  template-UV space, not raw 2D projection (pose-sensitive);
  per-frame topology jumps make it better for masks/visualization
  than features.
- **ContourParameters** 🟡/🔵: face outline (jawline) curvature and
  region contours now 🟡; true iso-depth contours need solver-fitted
  mesh depth 🔵. MediaPipe z is pseudo-depth; semantics must be
  distinguished in capabilities.
- **CurvatureField** 🔵: per-vertex mean/Gaussian curvature
  approximation on the fitted mesh; wrinkle/compression signature.
- **LaplacianCoordinates** 🔵: differential coordinates,
  pose-invariant local shape; research feature.
- **RegionMetrics** 🟡: region centroids/areas, anthropometric
  distances/ratios/angles (EAR, MAR, brow-eye distance, mouth-corner
  angle). Cheap, stable, interpretable, widely reused.
- **SymmetryField** 🟡: left/right mirror-difference map
  (displacement/strain asymmetry). Direct signal for contempt
  (AU12+14) and unilateral movement.
- **MotionField** 🟡: landmark velocity/acceleration field, regional
  motion energy; landmark-space optical flow without pixel access.
- **TrajectorySpectrum** 🟡: FFT/DCT coefficients of landmark/AU
  trajectories (tremor, rhythmic movement). Medical-claim boundary
  applies.
- **PhaseSegmentation** 🟡: generic onset/apex/offset segmenter for
  any channel (AU, blendshape, strain).
- **AVSynchrony** 🟡: lip-motion vs audio-envelope correlation,
  speaking-face determination, turn-taking cues.

### Explicitly not encapsulated

- **IdentityCoefficients (253)** ⛔: equivalent to a face-recognition
  template. Solver-internal only, never API (privacy rule:
  normalization only, never identification).
- **Pixel appearance features** (skin color, texture, rPPG heart
  rate) ⛔/🔵: the base does not expose pixels; rPPG carries health
  claims and needs separate discussion and validation.
- **EmotionEstimate / VoiceEmotionEstimate**: L3 app outputs exposed
  via `ModuleEventBus`, not derived measurements.
- **Deception or true-emotion claims**: never output.

## Capability matrix

| Signal | MediaPipe | GLR fp16 |
|---|---|---|
| L1 landmarks | ✅ 478 + iris | ✅ 729 + uncertainty |
| L1 expression channels | ✅ 52 blendshapes | 🔵 solver (383) |
| HeadPose | 🟡 enable matrix | 🔵 solver |
| Gaze | 🟡 iris + eyeLook | 🔵 ring validation / solver |
| EyeState / blink | 🟡 | 🟡 orbital points |
| ActionUnits | 🟡 mapping validation | 🔵 |
| RegionStrain | coarse only | 🔵 |
| MouthKinematics | 🟡 | 🟡/🔵 frame rate |
| Pupil diameter | ⛔ | ⛔ |

Audio L1/L2 are face-backend independent.

## Resolved questions (2026-12-23)

1. ExpressionCoefficients (383) are **L2**: solver-derived under
   regularization/locking assumptions, not raw measurement.
2. L2 interface shape is **hybrid**: one strongly-typed Source per
   signal family, a common signal header (timing/confidence/source),
   and a registry for capability discovery.
3. Event and frame-stream signals share **one subscription
   mechanism with two payload contracts**: sampled signals vs
   interval events (onset/offset/duration); events are never forced
   onto a frame grid.
4. Calibration state is held by **L2 services** (personal baseline,
   gaze calibration; versioned profiles), read-only for apps;
   app-specific thresholds stay in apps.
5. GLR variance is a **dedicated `uncertainties` field**, formalized
   before more consumers appeared; landmark z is never borrowed.
6. Inference time and frame rate are **exposed**: per-observation
   latency via `SignalTiming`, aggregate fps/drops via `SyncHealth`.
7. Timing/synchronization model as specified above; synchronization
   results are part of L2 output contracts.
