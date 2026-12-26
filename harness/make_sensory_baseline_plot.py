#!/usr/bin/env python3
"""Five-number sensory baseline chart from streaming_consistency JSON.

Panels: fused accuracy (whole-clip vs streaming final stride, Wilson
CI), NEUTRAL false-alarm events/min, label switches/min,
time-to-correct (median + censored fraction), ECE (streaming vs
whole-clip single-step). Enrolled vs population calibration states.

With --subset-csv (a results.csv from an earlier, smaller run), the
chart instead compares that subset run against --json (the formal
full-tree run) on the five streaming numbers, per calibration state.
"""
import argparse
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STATES = ["enrolled", "population"]
COLORS = {"enrolled": "#2563eb", "population": "#d97706"}


def _subset_values(path):
    """{(state, metric): (value, ci_lo, ci_hi)} from a results.csv."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["protocol"] != "streaming":
                continue
            ci = (float(row["ci_lo"]), float(row["ci_hi"])) \
                if row["ci_lo"] else (None, None)
            out[(row["state"], row["metric"])] = \
                (float(row["value"]), ci[0], ci[1])
    return out


def compare_plot(r, subset_csv, out_path):
    """Subset (hatched grey) vs formal (state colour), five numbers."""
    sub = _subset_values(subset_csv)
    # (title, ylabel, subset metric, scale, formal getter, fmt)
    def formal_acc(s):
        m = r["states"][s]["streaming"]
        return (m["final_stride_accuracy"] * 100,
                m["final_stride_wilson95"][0] * 100,
                m["final_stride_wilson95"][1] * 100)

    def formal_sensory(metric):
        def get(s):
            st = r["states"][s]["streaming"]
            v = st["sensory"][metric]
            ci = st["sensory_bootstrap95"].get(metric, [v, v])
            return v, ci[0], ci[1]
        return get

    panels = [
        ("Fused accuracy, final stride", "% (Wilson 95% CI)",
         "fused_final_stride_accuracy", 100.0, formal_acc, "{:.1f}"),
        ("NEUTRAL false alarms", "events / min true-neutral",
         "neutral_far_events_per_min", 1.0,
         formal_sensory("neutral_far_events_per_min"), "{:.1f}"),
        ("Label flicker", "switches / min",
         "label_switches_per_min", 1.0,
         formal_sensory("label_switches_per_min"), "{:.1f}"),
        ("Time-to-correct (k=2)", "median s (+ % never settles)",
         "ttc_median_s", 1.0, formal_sensory("ttc_median_s"), "{:.2f}"),
        ("ECE, streaming steps", "ECE (bootstrap 95% CI)",
         "ece", 1.0, formal_sensory("ece"), "{:.3f}"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    x = np.arange(len(STATES))
    for ax, (title, ylabel, metric, scale, getter, fmt) in \
            zip(axes, panels):
        for j, (label, is_formal) in enumerate(
                [("VM subset", False), ("formal full-tree", True)]):
            vals, lo, hi = [], [], []
            for s in STATES:
                if is_formal:
                    v, c_lo, c_hi = getter(s)
                else:
                    v, c_lo, c_hi = sub[(s, metric)]
                    v, c_lo, c_hi = v * scale, \
                        (c_lo * scale if c_lo is not None else v), \
                        (c_hi * scale if c_hi is not None else v)
                vals.append(v); lo.append(v - c_lo); hi.append(c_hi - v)
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=label,
                   color=([COLORS[s] for s in STATES] if is_formal
                          else "#cbd5e1"),
                   hatch=None if is_formal else "//",
                   edgecolor="#64748b", linewidth=0.6,
                   yerr=[lo, hi], capsize=3, error_kw={"lw": 1})
            for i, v in enumerate(vals):
                ax.annotate(fmt.format(v),
                            (x[i] + (j - 0.5) * 0.38, v + hi[i]),
                            ha="center", va="bottom", fontsize=7.5)
        if metric == "ttc_median_s":
            for i, s in enumerate(STATES):
                cens_sub = sub[(s, "ttc_censored_fraction")][0] * 100
                cens_for = r["states"][s]["streaming"]["sensory"][
                    "ttc_censored_fraction"] * 100
                ax.annotate(f"never {cens_sub:.0f}%→{cens_for:.0f}%",
                            (x[i], ax.get_ylim()[1] * 0.82),
                            ha="center", fontsize=7.5, color="#334155")
        ax.set_xticks(x, STATES); ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.grid(axis="y", alpha=0.3); ax.tick_params(labelsize=9)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Sensory baseline, subset vs formal: CREMA-D streaming "
        f"simulation; formal eval actors {r['eval_actors'][0]}-"
        f"{r['eval_actors'][-1]}, n={r['n_eval']} clips (train "
        f"{r['train_actors'][0]}-{r['train_actors'][-1]}, "
        f"n={r['n_train']}); subset eval 1016-1020, n=404 "
        "(train 1001-1015, n=1,217)", fontsize=11)
    fig.tight_layout()
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print("saved", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--subset-csv", default=None,
                    help="earlier results.csv; switches to "
                         "subset-vs-formal comparison chart")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = json.load(open(args.json))
    if args.subset_csv:
        compare_plot(r, args.subset_csv, args.out)
        return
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
