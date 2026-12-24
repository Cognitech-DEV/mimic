# Heterogeneous architecture simulation (relative only)

Question (Kiji, 2026-12-24): simulate CPU-only / CPU+GPU / CPU+GPU+NPU
in the harness and get *relative* numbers for whether heterogeneous
offload helps, before device delegate numbers exist.

Script: `harness/hetero_sim.py` (run on pop-os harness `.venv`;
relative paths, fresh-clone runnable). Outputs: `hetero_sim.png`,
`sweep.csv`, `summary.json`.

## Method and assumptions (all stated, none measured on device)

- Discrete-event pipeline: preprocess(CPU) -> GLR(delegate) ->
  solver(CPU) -> classifier+L2(CPU); audio(CPU, independent);
  overlay(GPU if present else CPU, after solver). Resource queues,
  saturated input (throughput = bottleneck rate), FIFO list scheduling.
- Relative stage costs, GLR on CPU-XNNPACK anchored at 100 units/frame
  (Fold8 GLR ~9-10 fps observation: GLR dominates; anchor sets scale
  only). Solver 3, preprocess 2, overlay 2, classifier+L2 1, audio 1
  (order-of-magnitude from harness host timings, e.g. solver warm
  3.4 ms vs GLR ~92 ms host).
- CPU GLR occupies all CPU servers (XNNPACK already multithreads);
  CPU parallelism swept 1/2/4 servers for the small stages.
- Energy proxy per frame = sum(cost x coefficient), coefficients
  CPU 1.0 / GPU 0.6 / NPU 0.25 per unit time — assumed for relative
  comparison, not measured power.
- Frame reuse: GLR+solver skipped on fraction r of frames
  (landmarks interpolated). Accuracy/staleness cost NOT modelled;
  only a staleness proxy (r/(1-r) frames) is reported.
- Every number is a ratio to the CPU-only baseline (=1.0).
  Absolute fps/ms/power require the on-device Benchmark
  three-delegate (CPU-XNNPACK/GPU/NNAPI) runs to calibrate the
  assumed delegate speedups and energy coefficients.

## Findings (relative, at assumed nominal speedups GPU s=2, NPU s=3)

| config | throughput | latency | energy/frame |
|---|---|---|---|
| CPU-only | 1.00 | 1.00 | 1.00 |
| CPU+GPU (s=2) | 1.89 | 0.53 | 0.35 |
| CPU+GPU+NPU (s=3) | 2.69 | 0.38 | 0.15 |
| CPU+GPU+NPU (s=3, reuse 0.5) | 5.01 | 0.38 | 0.10 |

- GLR delegate speedup is the lever; everything else is noise by
  comparison because GLR is ~94% of frame cost. Throughput tracks
  speedup almost linearly until s~8 (still GLR-bound).
- At equal speedup, GPU and NPU throughput are nearly identical
  (GPU slightly lower: overlay shares the GPU). The NPU case rests
  on (a) higher achievable speedup and (b) the energy proxy, not on
  architecture magic. If NNAPI delegate speedup on Fold8 is ~1
  (operator fallback), NPU path gains nothing — device measurement
  decides.
- CPU parallelism 1->4 servers: +4% (GPU) to +18% (NPU s=3, where
  CPU small-stage queueing starts to matter). Scheduling/parallelism
  is a second-order lever, confirming the earlier assessment:
  heterogeneous scheduling lowers latency/energy, it does not move
  the GLR bottleneck.
- Frame reuse is the strongest software lever after delegate
  speedup (reuse 0.5 roughly doubles throughput at any arch), at a
  staleness cost this sim does not price. Needs an accuracy-vs-reuse
  experiment before adoption.
- Latency floor: even s=8 only reaches 0.18 relative — the fixed
  CPU stages (preprocess+solver+overlay ~7 units) become the floor.

Verdict: worth building the delegate selector + scheduling layer
(relative gains are large IF delegate speedup >=2 materialises);
custom kernels not justified by this model. Next step is calibration:
Benchmark CPU/GPU/NNAPI sustained fps on Fold8 replaces assumed
s=2/s=3 with measured ratios, then re-run this sim.
