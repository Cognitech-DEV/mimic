# Architecture

## Pipeline

```
CameraX ImageAnalysis (front camera, latest-frame backpressure)
  -> tracking.FaceTracker            (MediaPipe Face Landmarker, LIVE_STREAM)
  -> core.FaceObservation            (478 landmarks, 52 blendshapes, pose matrix)
  -> solver.ExpressionSolver         (calibration, gains, retargeting)
  -> core.BlendshapeFrame            (68 OpenXR blendshapes + head pose)
  -> renderer.AvatarRenderer         (GNM head, blendshape-delta deformation)
  -> export                          (video; JSON/CSV blendshape curves)
```

Interfaces are defined before implementations so each stage can be swapped:
MediaPipe today, GNM Prediction GLR `edge_xxs` as a conditional accuracy
mode later; renderer behind an interface so Filament vs OpenGL ES can be
decided by measurement.

## Asset strategy

The full GNM expression basis (383 dimensions x 17,821 vertices) is too large
to ship raw. The offline pipeline in `tools/asset-pipeline/` precomputes
per-blendshape vertex deltas for the 68 OpenXR blendshapes
(68 x 17,821 x 3 x 2 bytes fp16, about 7.3 MB) plus the neutral mesh and
topology. Assets are versioned, checksummed (SHA-256), and fetched from
upstream sources; they are never committed to git.

Identity is a 253-dimension vector. The default avatar uses a neutral
identity. Personal identity fitting (GNM Prediction GMR + Fitter, about
3.5 GB of models) runs cloud-side or offline; only the identity vector is
transferred to the phone, where driving stays fully on-device.

## Performance budget (targets, unverified)

- 30 fps sustained on a current flagship and a mid-range device
- <100 ms end-to-end latency (camera exposure to rendered frame)
- Per-stage timings exposed in the debug overlay; regressions are CI-visible
  only after device benchmarking exists (v0.2.0)

## Threading

- Camera analysis on a dedicated executor; latest-frame-only backpressure
- Tracking callbacks deliver observations; solver is pure and synchronous
- Rendering on the GL/render thread; UI state via Compose state flows
