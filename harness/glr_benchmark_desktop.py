"""Desktop proxy benchmark for GLR fp16 (NOT a phone measurement).

Measures, on this host CPU only:
  - GLR fp16 latency with XNNPACK on/off x threads 1/2/4/8
    (interleaved rounds to mitigate host contention)
  - expression solver latency, cold start vs warm start
    (previous frame's coefficients + similarity transform)

These numbers are a relative proxy for delegate/thread/solver
choices. They must NOT be extrapolated to phone fps: phone SoC,
GPU delegate, camera pipeline and thermal limits are all absent
here. The device gate (>=10 fps sustained, see docs/glr-benchmark.md)
can only be settled by the in-app benchmark mode on a real phone.

Inputs are synthetic (seeded noise frames; template-projected
landmarks for the solver), so no dataset is needed and latency is
content-independent to first order for this dense model.

Usage (from harness/):
  python3 glr_benchmark_desktop.py \
      --model /path/to/model_fp16.tflite \
      --gnm-head /path/to/gnm_head.npz \
      --metadata /path/to/metadata.json \
      --out ../results/glr-benchmark/desktop_proxy.csv
Model weights are never committed; fetch/generate them per
app/build.gradle.kts (fp32 SHA-pinned download + fp16 surgery).
"""
import argparse
import os

# Single-thread BLAS: solver matrices are small; multithreaded BLAS
# only adds oversubscription noise (measured: seconds vs ~0.1 s).
# GLR thread counts are set explicitly on the interpreter instead.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import csv
import json
import pathlib
import platform
import time

import numpy as np


def percentile(values, q):
    return float(np.percentile(np.array(values), q))


def bench_glr(model_path, frames, rounds):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    configs = [(xnn, th) for xnn in (False, True) for th in (1, 2, 4, 8)]
    interp = {}
    for xnn, th in configs:
        it = Interpreter(
            model_path=str(model_path),
            num_threads=th,
            experimental_op_resolver_type=(
                OpResolverType.AUTO
                if xnn
                else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            ),
        )
        it.allocate_tensors()
        inp = it.get_input_details()[0]["index"]
        it.set_tensor(inp, frames[0][None])
        it.invoke()  # warmup, excluded
        interp[(xnn, th)] = (it, inp)
    lat = {c: [] for c in configs}
    for rnd in range(rounds):
        print('glr round', rnd, flush=True)
        for cfg in configs:
            it, inp = interp[cfg]
            for frame in frames:
                t0 = time.perf_counter()
                it.set_tensor(inp, frame[None])
                it.invoke()
                lat[cfg].append((time.perf_counter() - t0) * 1000)
    rows = []
    for xnn, th in configs:
        values = lat[(xnn, th)]
        rows.append(
            {
                "section": "glr_fp16",
                "config": f"xnnpack={'on' if xnn else 'off'} threads={th}",
                "n": len(values),
                "latency_ms_mean": round(float(np.mean(values)), 2),
                "latency_ms_median": round(percentile(values, 50), 2),
                "latency_ms_p95": round(percentile(values, 95), 2),
                "host_fps_from_median": round(1000.0 / percentile(values, 50), 2),
            }
        )
    return rows


def bench_solver(gnm_head, metadata, frames_count, rounds):
    """Cold vs warm solver latency on template-projected landmarks."""
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    import glr_expression_solver as solver_mod

    # Point the solver at the caller-supplied asset directory.
    asset_dir = pathlib.Path(gnm_head).parent
    solver_mod.ROOT = asset_dir.parent
    # fast_solver imports GlrExpressionSolver from the same module.
    from fast_solver import FastSolver

    solver = FastSolver()
    rng = np.random.default_rng(0)
    # Project template landmarks into 448px ROI coords (scale ~800,
    # centred), add small per-frame jitter + expression offset so
    # warm starts are realistic rather than identical.
    base = solver.template * 800.0 + np.array([224.0, 224.0])
    sequence = [
        base + rng.normal(0, 1.5, base.shape) + np.array([i * 0.3, 0.0])
        for i in range(frames_count)
    ]
    variances = np.full((729, 1), 4.0)
    rows = []
    for mode in ("cold", "warm"):
        lat = []
        for _ in range(rounds):
            c_prev, t_prev = None, None
            for landmarks in sequence:
                t0 = time.perf_counter()
                _, _, c_prev, t_prev = solver.solve_fast(
                    landmarks,
                    variances,
                    iters=4,
                    c0=c_prev if mode == "warm" else None,
                    T0=t_prev if mode == "warm" else None,
                )
                lat.append((time.perf_counter() - t0) * 1000)
        rows.append(
            {
                "section": "solver",
                "config": f"{mode} iters=4",
                "n": len(lat),
                "latency_ms_mean": round(float(np.mean(lat)), 3),
                "latency_ms_median": round(percentile(lat, 50), 3),
                "latency_ms_p95": round(percentile(lat, 95), 3),
                "host_fps_from_median": round(1000.0 / percentile(lat, 50), 1),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="GLR fp16 .tflite path")
    parser.add_argument("--gnm-head", help="gnm_head.npz (solver section)")
    parser.add_argument("--metadata", help="metadata.json (solver section)")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", default="../results/glr-benchmark/desktop_proxy.csv")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    frames = [
        rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
        for _ in range(args.frames)
    ]
    rows = bench_glr(args.model, frames, args.rounds)
    if args.gnm_head and args.metadata:
        rows += bench_solver(args.gnm_head, args.metadata, args.frames, args.rounds)
    else:
        print("solver section skipped: --gnm-head/--metadata not given")

    host = f"{platform.system()} {platform.machine()} {platform.processor() or ''}".strip()
    for row in rows:
        row["host"] = host
        row["note"] = "desktop proxy only; not phone fps"
        print(row)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
