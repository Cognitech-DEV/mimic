#!/usr/bin/env python3
"""Power / sample-size analysis for Mimic T1 (corpus) and T2 (live) tiers.

Pure standard library; runs from a fresh clone:
    cd harness && python3 power_analysis.py
Writes CSVs to ../results/sample-expansion/ and prints a summary.

Methods
-------
- Accuracy CI: Wilson score interval (reported half-width) and the normal
  approximation n = z^2 p(1-p) / h^2 for planning.
- Paired comparison of two classifiers on the same clips: McNemar test,
  Connor (1987) sample-size formula. Inputs are the accuracy difference
  delta and the discordant-pair rate pd = P(exactly one model correct).
  pd >= delta always; pd is typically 0.10-0.30 for models at 70-85%.
- Per-class recall CI: same binomial planning, per class.
- Actor clustering: design effect DEFF = 1 + (m-1)*ICC, effective
  n = n / DEFF, where m = clips per actor and ICC = intra-actor
  correlation of correctness. Cluster bootstrap (resample actors with
  replacement, keep all their clips) is the recommended estimator;
  a small deterministic simulation below shows why clip-level CIs
  under-cover when ICC > 0.
"""
import csv
import math
import os
import random

Z95 = 1.959963984540054
Z_POWER = {0.80: 0.8416212335729143, 0.90: 1.2815515655446004}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "results", "sample-expansion")


def wilson_half_width(p, n, z=Z95):
    if n == 0:
        return float("nan")
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # report max distance from p to an endpoint (asymmetric interval)
    return max(centre + half - p, p - (centre - half))


def n_for_half_width(p, h, z=Z95):
    return math.ceil(z * z * p * (1 - p) / (h * h))


def mcnemar_n(delta, pd, power=0.80, alpha_z=Z95):
    """Connor 1987: total paired clips needed (two-sided alpha=0.05)."""
    if pd < delta:
        return None
    zb = Z_POWER[power]
    num = (alpha_z * math.sqrt(pd) + zb * math.sqrt(pd - delta * delta)) ** 2
    return math.ceil(num / (delta * delta))


def deff(m, icc):
    return 1.0 + (m - 1) * icc


def write_csv(name, header, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
    return path


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1. CI half-width vs n -------------------------------------------
    rows = []
    for p in (0.60, 0.70, 0.761, 0.80, 0.50):
        for n in (200, 400, 600, 902, 1200, 2000, 3000, 3200, 4200,
                  5000, 6902, 10000):
            rows.append([p, n, round(100 * wilson_half_width(p, n), 2)])
    write_csv("ci_width_vs_n.csv",
              ["accuracy_p", "n_clips", "wilson95_half_width_pt"], rows)

    rows = []
    for p in (0.50, 0.60, 0.70, 0.761, 0.80):
        for h_pt in (3.0, 2.5, 2.0, 1.5, 1.0, 0.5):
            rows.append([p, h_pt, n_for_half_width(p, h_pt / 100.0)])
    write_csv("n_for_ci_half_width.csv",
              ["accuracy_p", "target_half_width_pt", "n_clips_iid"], rows)

    # 2. Paired (McNemar) n -------------------------------------------
    rows = []
    for delta_pt in (1, 2, 3, 5):
        for pd in (0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
            for power in (0.80, 0.90):
                n = mcnemar_n(delta_pt / 100.0, pd, power)
                rows.append([delta_pt, pd, power, n if n else "infeasible"])
    write_csv("paired_mcnemar_n.csv",
              ["delta_pt", "discordant_rate_pd", "power", "n_paired_clips"],
              rows)

    # 3. Per-class recall ---------------------------------------------
    rows = []
    for recall in (0.50, 0.60, 0.70, 0.80):
        for h_pt in (10, 7.5, 5, 3):
            n_class = n_for_half_width(recall, h_pt / 100.0)
            rows.append([recall, h_pt, n_class, 6 * n_class])
    write_csv("per_class_recall_n.csv",
              ["recall", "target_half_width_pt", "n_per_class",
               "n_total_6class_balanced"], rows)

    # 4. Actor clustering ---------------------------------------------
    rows = []
    scenarios = [
        ("current CREMA-D val (902/11)", 902, 11),
        ("T1 audio Emozionalmente-like (6902/431)", 6902, 431),
        ("T1 AV MEAD front subset (3600/60)", 3600, 60),
        ("T1 generic 3200/40", 3200, 40),
        ("T1 generic 3200/80", 3200, 80),
        ("T2 live 2400/60 (40 each)", 2400, 60),
        ("T2 live 3600/60 (60 each)", 3600, 60),
        ("T2 live 3600/30 (120 each)", 3600, 30),
    ]
    for label, n, actors in scenarios:
        m = n / actors
        for icc in (0.0, 0.01, 0.02, 0.05, 0.10):
            d = deff(m, icc)
            n_eff = n / d
            rows.append([label, n, actors, round(m, 1), icc, round(d, 2),
                         round(n_eff),
                         round(100 * wilson_half_width(0.761, max(1, round(n_eff))), 2)])
    write_csv("cluster_design_effect.csv",
              ["scenario", "n_clips", "actors", "clips_per_actor_m", "icc",
               "deff", "n_effective", "ci_half_width_pt_at_p761"], rows)

    # 5. Simulation: clip-level CI coverage under clustering ----------
    # Beta-binomial actor effects: actor accuracy ~ Beta(a,b) with mean
    # 0.761 and ICC = 1/(a+b+1). Deterministic seed.
    rng = random.Random(20261226)
    rows = []
    for actors, m in ((11, 82), (40, 80), (80, 40), (431, 16)):
        for icc in (0.0, 0.02, 0.05):
            reps = 2000
            cover_clip = cover_cluster = 0
            p_true = 0.761
            if icc == 0:
                a = b = None
            else:
                s = 1.0 / icc - 1.0
                a, b = p_true * s, (1 - p_true) * s
            for _ in range(reps):
                per_actor = []
                for _i in range(actors):
                    pa = p_true if icc == 0 else rng.betavariate(a, b)
                    k = sum(1 for _j in range(m) if rng.random() < pa)
                    per_actor.append(k)
                n = actors * m
                phat = sum(per_actor) / n
                hw = wilson_half_width(phat, n)
                if abs(phat - p_true) <= hw:
                    cover_clip += 1
                # cluster-robust (actor-level) SE
                means = [k / m for k in per_actor]
                mu = sum(means) / actors
                var = sum((x - mu) ** 2 for x in means) / (actors - 1)
                se = math.sqrt(var / actors)
                if abs(phat - p_true) <= Z95 * se:
                    cover_cluster += 1
            rows.append([actors, m, actors * m, icc,
                         round(100 * cover_clip / reps, 1),
                         round(100 * cover_cluster / reps, 1)])
    write_csv("cluster_coverage_simulation.csv",
              ["actors", "clips_per_actor", "n_clips", "icc",
               "clip_level_wilson_coverage_pct",
               "actor_cluster_robust_coverage_pct"], rows)

    # Summary ----------------------------------------------------------
    print("\nKey numbers (p=0.761 unless stated):")
    print(f"  current val n=902: Wilson half-width "
          f"{100*wilson_half_width(0.761, 902):.2f} pt (iid assumption)")
    for h in (2.0, 1.5, 1.0):
        print(f"  n for +/-{h} pt: {n_for_half_width(0.761, h/100)} iid; "
              f"{n_for_half_width(0.50, h/100)} worst-case p=0.5")
    for delta in (2, 3, 5):
        for pd in (0.10, 0.15, 0.20, 0.30):
            print(f"  paired delta={delta}pt pd={pd}: "
                  f"n80={mcnemar_n(delta/100, pd, 0.80)} "
                  f"n90={mcnemar_n(delta/100, pd, 0.90)}")
    print(f"  per-class recall +/-5pt at recall 0.70: "
          f"{n_for_half_width(0.70, 0.05)} per class, "
          f"{6*n_for_half_width(0.70, 0.05)} total balanced")


if __name__ == "__main__":
    main()
