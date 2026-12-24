#!/usr/bin/env python3
"""Plot for results/live-bias/: fused accuracy + NEUTRAL recall under
clip protocol, live v1 protocol, and fixed v2 protocol (val actors
1081-1091, GNM path). Numbers from live_bias_eval.py /
export_phase2_models.py reports; edit VALUES when re-running.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (label, fused acc %, NEUTRAL recall %) — filled from run reports.
VALUES = [
    ("clip, enrolled\n(reported)", 76.1, 86.4),
    ("clip, population\ncal into v1 model", 56.0, 17.4),
    ("live v1 unenrolled\n(app audio+pad4s)", 18.8, 0.0),
    ("live v2 enrolled", 75.1, 87.9),
    ("live v2 population", 63.1, 68.2),
]


def main():
    rows = [r for r in VALUES if r[1] is not None]
    labels = [r[0] for r in rows]
    acc = [r[1] for r in rows]
    neu = [r[2] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - 0.2, acc, 0.4, label="fused accuracy (GNM)")
    ax.bar(x + 0.2, neu, 0.4, label="NEUTRAL recall")
    for i, (a, n) in enumerate(zip(acc, neu)):
        ax.text(i - 0.2, a + 1, f"{a:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.2, n + 1, f"{n:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% (val actors 1081-1091, 902 clips)")
    ax.set_title("Live bias: protocol mismatch collapse and v2 fix")
    ax.legend()
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / \
        "results" / "live-bias" / "live_bias.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
