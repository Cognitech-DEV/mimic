# GLR on-device benchmark

Purpose: settle the GNM GLR adoption gate (AGENTS.md) — sustained
>=10 fps on a mid-range phone, else keyframe-only or dropped.
Desktop numbers (`results/glr-benchmark/`, `harness/glr_benchmark_desktop.py`)
are a relative proxy only and never extrapolate to phone fps.

## In-app benchmark mode

MediaPipe remains the default main path. Both backends are
selectable in the Benchmark tab (and in Live / Settings); the
selection is persisted and switching rebuilds the face source.

1. Install the debug APK (built on pop-os; GitHub Actions is not used).
2. Grant camera permission. In the Benchmark tab select the backend
   (MediaPipe 478 or GNM GLR 729; stop the session to switch).
   Pick the acceleration delegate for a three-way comparison:
   CPU-XNNPACK (GLR fp16 + XNNPACK, 4 threads), GPU (fp16 + GPU
   delegate), or NNAPI (fp16 + NNAPI delegate; partitions route to
   the vendor NPU/DSP when the driver supports them, unsupported
   ops fall back inside NNAPI — MediaPipe has no NNAPI delegate
   and runs CPU with an explicit label). The Delegate line shows
   what actually ran — a `CPU-XNNPACK fallback` label means that
   run is a CPU run, not a GPU/NNAPI result.
3. Tap "Record session". Frames go to the selected backend (GLR:
   fp16 asset; falls back to fp32 asset if the fp16 asset was not
   generated at build time — check the label / build log before
   trusting a run). MediaPipe timing is submit-to-result latency
   (preprocess reported as 0).
4. Keep the phone unplugged or note charging state, screen on,
   face in frame, normal room temperature. Run at least 3 minutes
   per path (5 preferred) so thermal throttling appears.
5. Read the panel: sustained fps (trailing 30 s), overall fps,
   total/inference mean + p95 ms, 10 s bucket fps series,
   throttle ratio (latest full bucket / first full bucket),
   verdict. First 10 frames are warmup and excluded.
6. Tapping "Stop session" ends the session, keeps the final numbers
   on screen, and logs a `FINAL` line; lines are also logged every
   5 s. Collect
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

- [ ] CPU-XNNPACK path, >=3 min, FINAL line captured
- [ ] GPU path, >=3 min, FINAL line captured,
      label confirms `glr-fp16-gpu` (not the init-failed fallback;
      no CompatibilityList pre-check — the delegate is tried for
      real and only an actual init exception falls back, recorded
      verbatim in the debug log)
- [ ] NNAPI path, >=3 min, FINAL line captured,
      label confirms `glr-fp16-nnapi` (not the init-failed fallback)
- [ ] fp16 asset confirmed present (not fp32 fallback)
- [ ] Bucket series inspected for thermal decay; throttle ratio noted
- [ ] Device / SoC / Android / charging state recorded
- [ ] Verdict vs >=10 fps sustained gate recorded in
      `results/glr-benchmark/README.md` and `results/DECISIONS.md`
