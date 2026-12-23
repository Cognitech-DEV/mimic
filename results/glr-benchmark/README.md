# GLR benchmark: desktop proxy + device gate preparation (2026-12-23)

## What this is / is not

Desktop proxy only. These host-CPU numbers must NOT be extrapolated
to phone fps (AGENTS.md): no phone SoC, no GPU delegate, no camera
pipeline, no thermal limits. The adoption gate — sustained >=10 fps
on a mid-range phone — is settled only by the in-app benchmark mode
(`docs/glr-benchmark.md`) on a real device, which has not run yet.

## Method

`harness/glr_benchmark_desktop.py`, GLR fp16 asset, synthetic seeded
frames (448x448), XNNPACK on/off x threads 1/2/4/8, interleaved
rounds (6 frames x 2 rounds = n=12 per config, warmup excluded).
Solver: FastSolver iters=4 on template-projected landmarks with
jitter, cold (zero init) vs warm (previous c/T), single-thread BLAS
(multithreaded BLAS measured seconds per solve from oversubscription
on this host; the script pins it to 1 thread).

Host caveat: shared VM (1.5 CPU cell) under heavy parallel load
(load average 15-18 from a concurrent extraction job). Absolute
latencies are inflated ~4-5x vs the earlier E4 run on this host
(fp16 XNNPACK 4 threads median 184.7 ms then, 851.5 ms here).
Only within-run ratios are usable.

## Results (`desktop_proxy.csv`)

Median latency, this run:

| config | median ms |
|---|---|
| fp16 XNNPACK off, 1/2/4/8 threads | 3851 / 3213 / 3542 / 3898 |
| fp16 XNNPACK on, 1/2/4/8 threads | 1287 / 1307 / 852 / 736 |
| solver cold iters=4 | 186 |
| solver warm iters=4 | 109 |

Findings (ratios only):

- XNNPACK is the dominant CPU lever: ~4.2x at 4 threads
  (3542 -> 852 ms), consistent with E4's ~4x. Without it the CPU
  path is not viable at any thread count.
- Thread scaling saturates/contends on this host; 4 threads (the
  app's current setting) is near the knee, 8 marginally better
  here but that is a contended-host artifact, not a phone setting
  recommendation.
- Solver warm start cuts median latency ~1.7x vs cold
  (186 -> 109 ms) at equal iterations; p95 is noise-dominated at
  n=12 under load. On-device, solver + GLR both count against the
  frame budget; warm start (and possibly fewer iterations) is
  required if the solver runs per frame.

## Device run: pending

No real-device number exists yet. Procedure and checklist:
`docs/glr-benchmark.md`. Verdict definition: PASS iff trailing-30 s
sustained fps >= 10 after >=60 s, per path (fp16 CPU XNNPACK /
fp16 GPU), with 10 s bucket series + throttle ratio recorded.
