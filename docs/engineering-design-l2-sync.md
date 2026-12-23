# Engineering design: L2 implementation, timestamps, multi-source sync

Status: design 2026-12-23 (Kiji direction). Builds on
`docs/api-layers.md` (catalog + timing decision) and
`docs/architecture.md`. This document is the implementation design;
no app code changes accompany it except interface stubs noted in §5.

## 1. L2 signal implementation design

Common rules: every L2 output carries `SignalHeader(timing,
confidence, sourceId)`; derived on the capture timeline of its L1
input (never re-stamped with production time); pure functions over
one frame unless marked windowed; cost budget per frame at 30 fps
is <2 ms total for the default overlay set on mid-range CPU
(measured in harness, §5).

| Signal | L1 input | Algorithm | Cost/frame | Output | Overlay UI |
|---|---|---|---|---|---|
| CanonicalLandmarks | 478/729 landmarks | Similarity Procrustes to template (478: MediaPipe canonical face; 729: GNM template subset), closed-form 2D + scale | ~0.05 ms | FloatArray xy, pose/scale invariant | foundation (not drawn) |
| HeadPose | MP transformationMatrix / solver | Matrix→quaternion+translation; GLR from solver similarity+pose v2 | negligible | HeadPose(q,t) | Benchmark readout, frontality |
| GazeEstimate | iris center + eye corners + eyeLook×8 | Iris offset normalized by eye width → yaw/pitch, fused with eyeLook channels, kappa calibration offset | negligible | yaw/pitch rad + confidence | Gaze overlay (arrows) |
| EyeState/blink | eyeBlink L/R or orbital extent | EAR + hysteresis threshold, event extraction onset/offset | negligible | openness + blink events | (readout) |
| ActionUnits (~15) | 52 blendshapes / 383 expr | Linear mapping table (harness-validated) / region regression | ~0.02 ms | AU intensities 0..1 | AU bars (future) |
| RegionStrain / DelaunayStrain | canonical landmarks + fixed triangulation | Per-triangle deformation gradient vs neutral template; strain tensor + area rate; uncertainty-weighted (GLR) | ~0.3 ms (729) | per-triangle strain | Strain overlay (heat) |
| VoronoiCells | canonical landmarks + face boundary polygon | Fortune/Delaunay dual in canonical space, cells clipped to face-boundary polygon (jawline+forehead outline); area/perimeter/adjacency | ~0.5–1 ms (729), topology flips expected | cell polygons + area rate | Voronoi overlay (face-boundary clipped) |
| ContourParameters | landmarks (+solver depth later) | Jawline/region outline curvature now; iso-depth contours only with fitted mesh depth (capability-flagged) | ~0.1 ms | contour polylines | Contours overlay |
| SymmetryField | canonical landmarks + mirror pairs | Mirror-difference displacement/strain per pair, interpolated field | ~0.1 ms | asymmetry map | Symmetry overlay |
| MouthKinematics | lip landmarks + jaw channels | Aperture, corner velocity, jaw offset sequences | negligible | frame sequence | lip-reading input |
| VoiceProsody / VoicedSegments | AudioFrame stream | Window aggregates (F0/energy dynamics, pause rate); VAD event extraction | windowed | aggregates + events | fusion input |
| SignalQuality | pose, uncertainty, audio quality | Frontality, visibility, mean uncertainty, convergence | negligible | 0..1 per stream | reliability weights, UI dots |
| AVSynchrony | lip aperture + audio envelope | Cross-correlation over sliding 2 s, lag estimate | windowed ~0.2 ms | correlation + lag ms | sync indicator |

Voronoi specifics (Kiji requirement): cells are clipped to the face
boundary — the boundary polygon is the canonical-space outline
(jawline + temple/forehead contour points, convexified only where
the outline is missing). Compute in canonical space so head pose
does not shear cells; render by inverse-transforming clipped
polygons to image space. Topology flips between frames are
acceptable for visualization; area-rate features use DelaunayStrain
instead (stable topology), per api-layers decision.

Overlay mapping (UI dropdown, Figma 2026-12-23): Landmarks=L1,
Contours=ContourParameters, Voronoi=VoronoiCells, Strain=
DelaunayStrain, Symmetry=SymmetryField, Gaze=GazeEstimate. One
overlay active at a time; computation only for the selected overlay
plus signals apps subscribe to (lazy derivation, derive-once cache
per frame).

## 2. Timestamp model landing

Already implemented: `base/SignalTiming.kt` (capture interval,
producedAt, sequence, clock domains, alignAt, AlignmentReport,
SyncHealth) with tests. Landing work:

- Camera: `ImageInfo.timestamp` is sensor-domain exposure start
  (device-dependent: some HALs report start, some midpoint —
  capability flag `sensorTimestampSemantics` probed at benchmark).
  Exposure duration from `CaptureResult.SENSOR_EXPOSURE_TIME` when
  available via Camera2 interop; else captureEnd = start + nominal
  frame interval, flagged estimated. `producedAtNs` =
  `SystemClock.elapsedRealtimeNanos()` at inference completion.
- Audio: `AudioRecord.getTimestamp(TIMEBASE_MONOTONIC)` gives
  (framePosition, nanoTime); each 512-sample frame's end time =
  anchor + (frameEndPosition − anchorPosition)/16000 s; start =
  end − 32 ms. Re-anchor every read; drift between sample clock
  and monotonic clock estimated from anchor slope, reported in
  SyncHealth.
- Unified timeline: all streams converted to ELAPSED_REALTIME
  domain via per-stream offset estimates (sensor→elapsed,
  audio→elapsed). Offsets are measured, not assumed: camera offset
  from comparing sensor timestamp progression against arrival
  elapsed time (median of deltas, exposure/queueing bias noted);
  audio offset is exact by construction (TIMEBASE_MONOTONIC ≈
  elapsed-realtime domain on Android, verified per device).
  Converted timings keep original domain + offset + offset
  uncertainty; skew figures carry that uncertainty.
- Sequence numbers per stream from capture (camera frame number,
  audio frame index); gaps = drops, exact regardless of offsets.

## 3. Multi-source synchronization

Sources: MediaPipe face (~30 fps), GLR face (device fps TBD,
possibly <15), audio frames (31.25 fps). Policies:

- Frame-level alignment (overlay, gaze, AV sync): `alignAt`
  NEAREST with tolerance = half the slower stream's median
  interval; HOLD_LAST for state-like signals (pose, quality).
  Interpolation only for continuous low-dimensional signals
  (head pose quaternion slerp, lip aperture) and always flagged
  `interpolated=true` with bracketing skew reported; never
  interpolate landmarks for feature extraction.
- Window alignment (emotion fusion): decision stride 250 ms;
  face window = trailing 3 s by capture-mid time, audio = last
  4 s of voiced frames by capture interval overlap. Window
  membership by capture time, not arrival; late results
  (produced after stride) join the next stride, never rewrite a
  past decision.
- Fusion tolerance: AlignmentReport attached to every fused
  estimate; worst skew >250 ms or missing stream → confidence
  scaled down by measured factor, modality dropout path taken
  explicitly (face-only/audio-only), never silent zero-fill.
- Drops/lateness: CameraX KEEP_ONLY_LATEST (drop is correct for
  live); GLR slower than camera → it consumes latest frame,
  sequence gaps recorded; audio never drops (ring buffer,
  overrun counted). Backpressure is per-source, no global lock.
- TimelineBuffer extension: ns-based keys (migrate from ms),
  `alignAt`/`windowByCapture` queries, per-buffer SyncHealth
  snapshot, capacity by time with hard sample cap.
- Sync quality metrics: per-stream median interval, jitter,
  dropped estimate, mean latency (SyncHealth, implemented);
  cross-stream offset + offset uncertainty + worst skew per
  fusion; AV lag from AVSynchrony as an independent check of
  audio↔video offset. UI: Benchmark screen shows fps/latency/
  jitter/drops per source and current worst skew; Live screen
  shows a sync dot (green ≤1 frame skew, amber ≤250 ms, red
  beyond/dropout).

## 4. Modules and interfaces (Kotlin)

```
base/        SignalTiming, TimelineBuffer (exists), ClockOffsetEstimator
l2/          SignalHeader, L2Registry (capability discovery)
l2/geometry/ CanonicalLandmarks, DelaunayStrain, VoronoiCells,
             ContourParameters, SymmetryField, RegionMetrics
l2/face/     HeadPoseSource, GazeEstimator, EyeState, ActionUnits,
             MouthKinematics
l2/audio/    VoiceProsody, VoicedSegments
l2/fusion/   SignalQuality, AVSynchrony, PersonalBaselineService
ui/overlay/  OverlayMode dropdown + renderers per mode
```

```kotlin
data class SignalHeader(val timing: SignalTiming,
                        val confidence: Float, val sourceId: String)
interface L2Source<T> {
    val signalId: String
    fun capabilities(): L2Capabilities
    fun subscribe(listener: (T) -> Unit): Subscription
}
// Frame-derived example:
data class VoronoiFrame(val header: SignalHeader,
                        val cells: List<ClippedCell>,   // canonical space
                        val boundary: List<Point2>,
                        val areaRate: FloatArray)
```

Event signals (blink, voiced segments) share the subscription
mechanism with interval payloads (onset/offset), per resolved
question 3 in api-layers.md. PersonalBaseline and gaze calibration
are L2 services (versioned profiles, read-only to apps).

## 5. Implementation order and verification

1. Clock offsets + ns TimelineBuffer + SyncHealth in Benchmark UI.
   Verify: harness synthetic streams with known offset/jitter/drops
   → estimator error <5 ms; on-device AV lag check (clap test).
2. CanonicalLandmarks + RegionMetrics + HeadPose (enable MP matrix).
   Verify: pose-invariance unit tests on recorded landmark sets.
3. Overlay set: Contours, Voronoi (boundary-clipped), Strain,
   Symmetry, Gaze renderers + dropdown. Verify: CREMA-D viz
   harness figures reproduced on-device; per-frame cost measured
   in Benchmark.
4. EyeState, MouthKinematics, VoiceProsody, VoicedSegments,
   SignalQuality → fusion reliability from measured quality.
   Verify: LOAO unchanged or better; dropout behavior tested.
5. ActionUnits mapping + PersonalBaseline service. Verify:
   harness AU validation; calibration convergence simulation
   (existing) ported to unit tests.
6. AVSynchrony + sync dot. Verify: synthetic lag recovery ±10 ms.

Each step: harness measurement first (sync error, cost ms), then
app implementation, CI green, DECISIONS entry. Interface stubs may
land ahead of implementations, marked provisional until a second
backend validates them.
