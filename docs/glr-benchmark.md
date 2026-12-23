# GLR on-device benchmark

Purpose: settle the GNM GLR adoption gate (AGENTS.md) — sustained
>=10 fps on a mid-range phone, else keyframe-only or dropped.
Desktop numbers (`results/glr-benchmark/`, `harness/glr_benchmark_desktop.py`)
are a relative proxy only and never extrapolate to phone fps.

## In-app benchmark mode

MediaPipe remains the default main path; benchmark mode is a
research switch in the overlay:

1. Install the debug APK (CI artifact `mimic-debug-apk`).
2. Grant camera permission. Leave "GPU acceleration" OFF for the
   CPU path (fp16 + XNNPACK, 4 threads), ON for the GPU path
   (fp16 + GPU delegate; if the device lacks support the overlay
   label shows `cpu-xnnpack-gpu-unsupported` — that run is a CPU
   run, not a GPU result).
3. Turn ON "GLR benchmark (fp16)". Frames now go to
   `GnmGlrFaceSource` (fp16 asset; falls back to fp32 asset if the
   fp16 asset was not generated at build time — check the label /
   build log before trusting a run).
4. Keep the phone unplugged or note charging state, screen on,
   face in frame, normal room temperature. Run at least 3 minutes
   per path (5 preferred) so thermal throttling appears.
5. Read the overlay: sustained fps (trailing 30 s), overall fps,
   total/inference mean + p95 ms, 10 s bucket fps series,
   throttle ratio (latest full bucket / first full bucket),
   verdict. First 10 frames are warmup and excluded.
6. Toggling benchmark mode or the GPU switch ends the session and
   logs a `FINAL` line; lines are also logged every 5 s. Collect
   with: `adb logcat -s MimicBenchmark`.

Total latency = preprocess (scale + pixel pack) + inference;
landmark post-processing is excluded (small, fixed 729 points).
Camera frame rate caps observable fps: if sustained fps plateaus
at the camera rate with low inference latency, the model is not
the bottleneck — record that instead of a model fps claim.

## Verdict

- `WARMING_UP` / `RUNNING`: under 60 s of post-warmup data; no
  verdict yet.
- `PASS`: at >=60 s, trailing-30 s sustained fps >= 10.
- `FAIL`: at >=60 s, sustained fps < 10.

Report per path: device model / SoC, Android version, charging
state, ambient notes, the FINAL logcat line, and bucket series.
A PASS on one flagship does not satisfy the mid-range gate;
record the device class with the number.

## Device checklist (first real-device run)

- [ ] CPU path (GPU off), >=3 min, FINAL line captured
- [ ] GPU path (GPU on), >=3 min, FINAL line captured,
      label confirms `glr-fp16-gpu` (not the unsupported fallback)
- [ ] fp16 asset confirmed present (not fp32 fallback)
- [ ] Bucket series inspected for thermal decay; throttle ratio noted
- [ ] Device / SoC / Android / charging state recorded
- [ ] Verdict vs >=10 fps sustained gate recorded in
      `results/glr-benchmark/README.md` and `results/DECISIONS.md`
