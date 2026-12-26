#!/usr/bin/env python3
"""Chart for results/tier-a-audio-retrain (reads its results.json)."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results/tier-a-audio-retrain"
r = json.load(open(OUT / "results.json"))

# label, acc%, cluster CI (or None), colour
bars = [
    ("Tier A CV\n(LGBM, OOF)", r["cv"]["lgbm"], "#2a7f62"),
    ("Tier A CV\n(logreg, OOF)", r["cv"]["logreg"], "#57a773"),
    ("CREMA-D eval\nTier A LGBM",
     r["crema_eval"]["lgbm_enrolled"], "#1d3557"),
    ("CREMA-D eval\nTier A logreg",
     r["crema_eval"]["logreg_enrolled"], "#457b9d"),
    ("CREMA-D eval\nshipped (Tier B)",
     {"acc": 0.516, "cluster95": None}, "#999999"),
    ("CREMA-D val*\nrich Tier B (A7)",
     {"acc": 0.585, "cluster95": None}, "#cccccc"),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (label, v, colour) in enumerate(bars):
    acc = v["acc"] * 100
    err = None
    if v.get("cluster95"):
        lo, hi = [x * 100 for x in v["cluster95"]]
        err = [[acc - lo], [hi - acc]]
    ax.bar(i, acc, color=colour, yerr=err, capsize=4,
           error_kw={"elinewidth": 1.2})
    ax.text(i, (hi + 1.2 if err else acc + 1.2), f"{acc:.1f}%", ha="center", fontsize=10)
ax.axhline(40, color="#c0392b", linestyle="--", linewidth=1)
ax.text(len(bars) - 0.4, 41, "pre-registered kill line 40%",
        color="#c0392b", fontsize=8, ha="right")
ax.set_xticks(range(len(bars)))
ax.set_xticklabels([b[0] for b in bars], fontsize=8.5)
ax.set_ylabel("audio accuracy, whole-clip (%)")
ax.set_ylim(0, 75)
ax.set_title("Tier A from-scratch audio retrain vs Tier B-trained "
             "references\n(error bars: actor-cluster bootstrap 95% CI; "
             "CREMA-D eval = consumed actors 1081-1091, 902 clips)",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "tier_a_audio.png", dpi=150)
print("wrote", OUT / "tier_a_audio.png")
