#!/usr/bin/env python3
"""Five-number sensory baseline chart from streaming_consistency JSON.

Panels: fused accuracy (whole-clip vs streaming final stride, Wilson
CI), NEUTRAL false-alarm events/min, label switches/min,
time-to-correct (median + censored fraction), ECE (streaming vs
whole-clip single-step). Enrolled vs population calibration states.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STATES = ["enrolled", "population"]
COLORS = {"enrolled": "#2563eb", "population": "#d97706"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = json.load(open(args.json))
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    x = np.arange(len(STATES))

    ax = axes[0]
    for j, (proto, key) in enumerate(
            [("whole_clip", "fused"), ("streaming", None)]):
        vals, lo, hi = [], [], []
        for s in STATES:
            if key:
                m = r["states"][s][proto][key]
                vals.append(m["accuracy"] * 100)
                lo.append((m["accuracy"] - m["wilson95"][0]) * 100)
                hi.append((m["wilson95"][1] - m["accuracy"]) * 100)
            else:
                m = r["states"][s][proto]
                vals.append(m["final_stride_accuracy"] * 100)
                lo.append((m["final_stride_accuracy"]
                           - m["final_stride_wilson95"][0]) * 100)
                hi.append((m["final_stride_wilson95"][1]
                           - m["final_stride_accuracy"]) * 100)
        ax.bar(x + (j - 0.5) * 0.38, vals, 0.38,
               label="whole-clip" if j == 0 else "streaming final stride",
               color=["#94a3b8", "#2563eb"][j],
               yerr=[lo, hi], capsize=3, error_kw={"lw": 1})
    ax.set_xticks(x, STATES); ax.set_ylabel("fused accuracy (%)")
    ax.set_title("Accuracy (Wilson 95% CI)"); ax.legend(fontsize=8)
    ax.set_ylim(0, 85)

    def sensory_panel(ax, metric, title, ylabel):
        vals, lo, hi = [], [], []
        for s in STATES:
            v = r["states"][s]["streaming"]["sensory"][metric]
            ci = r["states"][s]["streaming"]["sensory_bootstrap95"][metric]
            vals.append(v); lo.append(v - ci[0]); hi.append(ci[1] - v)
        ax.bar(x, vals, 0.55, color=[COLORS[s] for s in STATES],
               yerr=[lo, hi], capsize=3, error_kw={"lw": 1})
        ax.set_xticks(x, STATES); ax.set_ylabel(ylabel); ax.set_title(title)

    sensory_panel(axes[1], "neutral_far_events_per_min",
                  "NEUTRAL false alarms", "events / min true-neutral")
    sensory_panel(axes[2], "label_switches_per_min",
                  "Label flicker", "switches / min")

    ax = axes[3]
    med = [r["states"][s]["streaming"]["sensory"]["ttc_median_s"]
           for s in STATES]
    cens = [r["states"][s]["streaming"]["sensory"]["ttc_censored_fraction"]
            * 100 for s in STATES]
    ax.bar(x, med, 0.55, color=[COLORS[s] for s in STATES])
    for i, c in enumerate(cens):
        ax.annotate(f"{c:.0f}% never\nsettles", (x[i], med[i]),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, STATES); ax.set_ylabel("median time-to-correct (s)")
    ax.set_title("Time-to-correct (k=2 strides)")
    ax.set_ylim(0, max(med) * 1.45)

    ax = axes[4]
    for j, proto in enumerate(["whole_clip", "streaming"]):
        vals = []
        for s in STATES:
            if proto == "whole_clip":
                vals.append(r["states"][s][proto]
                            ["sensory_single_step"]["ece"])
            else:
                vals.append(r["states"][s][proto]["sensory"]["ece"])
        ax.bar(x + (j - 0.5) * 0.38, vals, 0.38,
               label="whole-clip" if j == 0 else "streaming steps",
               color=["#94a3b8", "#2563eb"][j])
    ax.set_xticks(x, STATES); ax.set_ylabel("ECE")
    ax.set_title("Confidence calibration error"); ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        f"Sensory baseline: CREMA-D streaming simulation, eval actors "
        f"{r['eval_actors'][0]}-{r['eval_actors'][-1]}, "
        f"n={r['n_eval']} clips (train {r['train_actors'][0]}-"
        f"{r['train_actors'][-1]}, n={r['n_train']})", fontsize=11)
    fig.tight_layout()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
