#!/usr/bin/env python3
"""Heterogeneous-architecture pipeline simulator for Mimic (relative units only).

Question (Kiji, 2026-12-24): can the harness simulate CPU-only / CPU+GPU /
CPU+GPU+NPU architectures and give *relative* numbers (not absolute) for
whether heterogeneous offload helps, before device numbers exist?

Model
-----
Discrete-event simulation of one frame's stage graph over resource queues:

    preprocess(CPU) -> GLR(delegate) -> solver(CPU) -> classifier+L2(CPU)
    audio features(CPU, independent, amortised per frame)
    overlay render(GPU if present else CPU, after solver)

Costs are RELATIVE units, anchored so GLR on CPU-XNNPACK = 100 units/frame
(consistent with the Fold8 observation of ~9-10 fps GLR, i.e. GLR dominates;
the anchor only sets the scale, every reported number is a ratio to the
CPU-only serial baseline). Other stage costs are order-of-magnitude relative
estimates from harness measurements (solver warm ~3.4 ms host vs GLR ~92 ms
host -> ~3-4 units; audio/overlay/classifier are small). They are swept /
stated as assumptions, not measured device values.

Architectures
-------------
- cpu       : everything on CPU (GLR CPU-XNNPACK), overlay on CPU.
- cpu+gpu   : GLR on GPU with speedup s_gpu, overlay on GPU,
              solver/audio/classifier stay on CPU, pipelined.
- cpu+gpu+npu: GLR on NPU with speedup s_npu, overlay on GPU, rest CPU.

Swept parameters: GLR delegate speedup, CPU parallelism (server count),
frame-reuse rate (GLR+solver run on only (1-r) of frames; reused frames
interpolate landmarks -- accuracy/staleness cost is NOT modelled, only a
staleness proxy in frames is reported).

Energy proxy: relative energy per frame = sum(stage cost x resource energy
coefficient), coefficients CPU 1.0 / GPU 0.6 / NPU 0.25 per unit time.
These are assumptions for relative comparison, swept in sensitivity output;
they are not measured power.

Outputs (results/hetero-sim/): hetero_sim.png, sweep.csv, summary.json.
All numbers relative to CPU-only baseline (=1.0). Absolute fps/ms/power
must come from the on-device Benchmark three-delegate measurement; this
simulator only ranks architectures and shows where the bottleneck moves.
"""
import argparse
import csv
import heapq
import json
import os

# Relative stage costs (units/frame). GLR CPU = 100 anchor.
COST = {
    "preprocess": 2.0,
    "glr": 100.0,
    "solver": 3.0,
    "classifier_l2": 1.0,
    "audio": 1.0,
    "overlay": 2.0,
}
ENERGY_COEF = {"cpu": 1.0, "gpu": 0.6, "npu": 0.25}  # per unit time, assumed


def stage_plan(arch, glr_speedup):
    """Return list of (stage, resource, cost, deps) for one fresh frame."""
    if arch == "cpu":
        glr_res, glr_cost, ov_res = "cpu", COST["glr"], "cpu"
    elif arch == "cpu+gpu":
        glr_res, glr_cost, ov_res = "gpu", COST["glr"] / glr_speedup, "gpu"
    elif arch == "cpu+gpu+npu":
        glr_res, glr_cost, ov_res = "npu", COST["glr"] / glr_speedup, "gpu"
    else:
        raise ValueError(arch)
    return [
        ("preprocess", "cpu", COST["preprocess"], []),
        ("glr", glr_res, glr_cost, ["preprocess"]),
        ("solver", "cpu", COST["solver"], ["glr"]),
        ("classifier_l2", "cpu", COST["classifier_l2"], ["solver"]),
        ("audio", "cpu", COST["audio"], []),
        ("overlay", ov_res, COST["overlay"], ["solver"]),
    ]


def simulate(arch, glr_speedup=1.0, cpu_servers=2, reuse=0.0, n_frames=600):
    """Discrete-event pipeline sim. Returns throughput (frames/unit-time),
    mean fresh-frame latency (units), energy/frame proxy, staleness proxy.

    Frames arrive back-to-back (saturated pipeline: throughput is the
    bottleneck rate, which is what matters when GLR < camera rate).
    Reused frames skip glr+solver (landmarks interpolated): they still pay
    preprocess/audio/overlay/classifier.
    """
    plan = stage_plan(arch, glr_speedup)
    servers = {"cpu": cpu_servers, "gpu": 1, "npu": 1}
    # resource -> heap of times when a server frees
    free_at = {r: [0.0] * n for r, n in servers.items()}
    for h in free_at.values():
        heapq.heapify(h)

    energy = 0.0
    latencies = []
    makespan = 0.0
    # Deterministic reuse pattern: frame i is fresh iff floor((i+1)*(1-r))
    # > floor(i*(1-r)); gives exact long-run fresh fraction (1-r).
    for i in range(n_frames):
        fresh = (int((i + 1) * (1 - reuse)) > int(i * (1 - reuse))) if reuse > 0 else True
        done = {}
        for stage, res, cost, deps in plan:
            if not fresh and stage in ("glr", "solver"):
                done[stage] = max([done[d] for d in deps], default=0.0)
                continue
            ready = max([done[d] for d in deps], default=0.0)
            if stage == "glr" and res == "cpu":
                # XNNPACK GLR already multithreads across cores: it occupies
                # ALL cpu servers, it does not run cpu_servers copies in
                # parallel at full speed.
                t_free = max(free_at[res])
                start = max(ready, t_free)
                end = start + cost
                free_at[res] = [end] * len(free_at[res])
                heapq.heapify(free_at[res])
            else:
                t_free = heapq.heappop(free_at[res])
                start = max(ready, t_free)
                end = start + cost
                heapq.heappush(free_at[res], end)
            done[stage] = end
            energy += cost * ENERGY_COEF[res]
        frame_end = max(done.values())
        makespan = max(makespan, frame_end)
        if fresh:
            latencies.append(frame_end)  # arrival at 0 in saturated model:
            # latency here is critical-path length only if queues empty;
            # corrected below by also computing empty-system latency.
    throughput = n_frames / makespan if makespan > 0 else 0.0

    # Empty-system (single frame, no queueing) latency = critical path.
    done = {}
    for stage, res, cost, deps in plan:
        done[stage] = max([done[d] for d in deps], default=0.0) + cost
    latency = max(done.values())

    staleness = reuse / (1 - reuse) if reuse < 1 else float("inf")  # frames
    return {
        "arch": arch,
        "glr_speedup": glr_speedup,
        "cpu_servers": cpu_servers,
        "reuse": reuse,
        "throughput": throughput,
        "latency_units": latency,
        "energy_per_frame": energy / n_frames,
        "staleness_frames": staleness,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "hetero-sim"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = simulate("cpu", 1.0, cpu_servers=2, reuse=0.0)
    rows = []

    def add(r):
        r = dict(r)
        r["throughput_rel"] = r["throughput"] / base["throughput"]
        r["latency_rel"] = r["latency_units"] / base["latency_units"]
        r["energy_rel"] = r["energy_per_frame"] / base["energy_per_frame"]
        rows.append(r)
        return r

    # Sweep 1: GLR delegate speedup x arch x reuse
    for arch in ("cpu+gpu", "cpu+gpu+npu"):
        for s in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
            for reuse in (0.0, 0.5):
                add(simulate(arch, s, reuse=reuse))
    add(simulate("cpu", 1.0, reuse=0.0))
    add(simulate("cpu", 1.0, reuse=0.5))
    # Sweep 2: CPU parallelism at nominal delegate speedups
    for servers in (1, 2, 4):
        add(simulate("cpu+gpu", 2.0, cpu_servers=servers))
        add(simulate("cpu+gpu+npu", 3.0, cpu_servers=servers))
    # Sweep 3: reuse rate at nominal speedups
    for reuse in (0.0, 0.25, 0.5, 0.75):
        add(simulate("cpu", 1.0, reuse=reuse))
        add(simulate("cpu+gpu", 2.0, reuse=reuse))
        add(simulate("cpu+gpu+npu", 3.0, reuse=reuse))

    with open(os.path.join(args.out, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    nominal = {
        "cpu": add(simulate("cpu", 1.0)),
        "cpu+gpu(s=2)": add(simulate("cpu+gpu", 2.0)),
        "cpu+gpu+npu(s=3)": add(simulate("cpu+gpu+npu", 3.0)),
        "cpu+gpu+npu(s=3,reuse=0.5)": add(simulate("cpu+gpu+npu", 3.0, reuse=0.5)),
    }
    summary = {
        "note": "RELATIVE units only; CPU-only baseline = 1.0. Absolute "
                "fps/ms/power require on-device Benchmark delegate runs.",
        "assumptions": {"stage_costs": COST, "energy_coef": ENERGY_COEF,
                        "cpu_servers_default": 2},
        "baseline_cpu_only": base,
        "nominal": {k: {kk: v[kk] for kk in
                        ("throughput_rel", "latency_rel", "energy_rel",
                         "staleness_frames")}
                    for k, v in nominal.items()},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---- plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("Mimic heterogeneous pipeline simulation — RELATIVE to CPU-only (=1.0)\n"
                 "simulated, not measured; calibrate with on-device Benchmark delegate runs",
                 fontsize=11)

    speedups = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    for ax, key, title, ylab in (
        (axes[0][0], "throughput_rel", "Relative throughput vs GLR delegate speedup",
         "throughput / CPU-only"),
        (axes[0][1], "latency_rel", "Relative fresh-frame latency vs GLR speedup",
         "latency / CPU-only"),
    ):
        for arch, style in (("cpu+gpu", "o"), ("cpu+gpu+npu", "s")):
            for reuse, ls in ((0.0, "-"), (0.5, "--")):
                ys = []
                for s in speedups:
                    r = simulate(arch, s, reuse=reuse)
                    ys.append(r["throughput"] / base["throughput"] if key == "throughput_rel"
                              else r["latency_units"] / base["latency_units"])
                ax.plot(speedups, ys, style, ls=ls, label=f"{arch} reuse={reuse}")
        ax.axhline(1.0, color="grey", lw=0.8)
        ax.set_xlabel("GLR speedup on delegate vs CPU-XNNPACK (assumed)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    ax = axes[1][0]
    labels = list(nominal.keys())
    x = range(len(labels))
    wdt = 0.25
    for j, key in enumerate(("throughput_rel", "latency_rel", "energy_rel")):
        ax.bar([i + (j - 1) * wdt for i in x],
               [nominal[k][key] for k in labels], width=wdt, label=key)
    ax.axhline(1.0, color="grey", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("relative to CPU-only")
    ax.set_title("Nominal point: GPU s=2, NPU s=3 (assumed)", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    ax = axes[1][1]
    reuses = [0.0, 0.25, 0.5, 0.75]
    for arch, s in (("cpu", 1.0), ("cpu+gpu", 2.0), ("cpu+gpu+npu", 3.0)):
        ys = [simulate(arch, s, reuse=r)["throughput"] / base["throughput"]
              for r in reuses]
        ax.plot(reuses, ys, "-o", label=arch)
    ax.set_xlabel("frame-reuse rate (GLR skipped fraction; staleness cost not modelled)")
    ax.set_ylabel("throughput / CPU-only")
    ax.set_title("Frame reuse lever (nominal speedups)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    plot_path = os.path.join(args.out, "hetero_sim.png")
    fig.savefig(plot_path, dpi=150)
    print(json.dumps(summary["nominal"], indent=2))
    print("plot:", plot_path)


if __name__ == "__main__":
    main()
