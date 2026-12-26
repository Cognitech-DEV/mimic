# Power analysis: how many clips / people do T1 and T2 need?

Date: 2026-12-26. Reproduce: `cd harness && python3 power_analysis.py`
(pure standard library, deterministic seed). CSVs in this directory:
`ci_width_vs_n.csv`, `n_for_ci_half_width.csv`, `paired_mcnemar_n.csv`,
`per_class_recall_n.csv`, `cluster_design_effect.csv`,
`cluster_coverage_simulation.csv`.

Context: current licence-clean validation is 76.1% on 902 CREMA-D clips
from 11 actors. Feedback: the sample is too small and the number does not
match perceived quality. This document sizes the fix. It does **not**
claim any accuracy; it only sizes samples. No clean >=80% claim is made
or implied anywhere here.

## Assumptions (read first)

- Accuracy near p = 0.76 unless stated; worst case p = 0.50 shown where
  it matters. 95% intervals, two-sided alpha = 0.05.
- "pt" = percentage points. Half-width = distance from estimate to one
  CI endpoint.
- Clips from the same actor are **not** independent. Every iid number
  below is a lower bound; Section 4 applies the clustering correction.
  The headline lesson: **actors are the scarce resource, not clips.**
- Paired comparisons assume both models run on identical clips
  (McNemar). Discordant rate pd = P(exactly one model correct).
  For two decent models pd is typically 0.10-0.30; it must be measured
  from the first paired run and the plan re-sized.

## 1. CI width vs n (iid)

Wilson 95% half-width at p = 0.761:

| n clips | half-width |
|---:|---:|
| 902 (current) | +/-2.89 pt |
| 2,000 | +/-1.87 pt |
| 3,000 | +/-1.53 pt |
| 3,200 | +/-1.48 pt |
| 4,200 | +/-1.29 pt |
| 6,902 | +/-1.02 pt |
| 10,000 | +/-0.84 pt |

Clips needed for a target half-width (iid):

| target | p=0.761 | p=0.50 (worst) |
|---:|---:|---:|
| +/-2.0 pt | 1,747 | 2,401 |
| +/-1.5 pt | 3,106 | 4,269 |
| +/-1.0 pt | 6,987 | 9,604 |

So the T1 goal ">=3,000 clips, CI <= +/-1.5 pt" is internally
consistent **only** under iid at p~0.76 (3,106 needed; 3,000 gives
+/-1.53 pt). At p=0.5 it needs 4,269. Recommendation: plan T1 at
**>=4,300 iid-equivalent clips** if +/-1.5 pt must hold regardless of
the accuracy level, or state the CI conditional on p. Clustering
(Section 4) pushes the raw clip count higher still, unless clips per
actor are kept small.

## 2. Paired comparisons: resolving 2 / 3 / 5 pt

McNemar (Connor 1987), total paired clips, power 80% / 90%:

| delta | pd=0.10 | pd=0.15 | pd=0.20 | pd=0.30 |
|---:|---:|---:|---:|---:|
| 2 pt | 1,960 / 2,623 | 2,941 / 3,937 | 3,923 / 5,250 | 5,885 / 7,877 |
| 3 pt | 870 / 1,164 | 1,306 / 1,748 | 1,742 / 2,331 | 2,614 / 3,499 |
| 5 pt | 312 / 417 | 469 / 627 | 626 / 837 | 940 / 1,257 |

Read: the current 902-clip set can resolve ~5 pt differences, and
3 pt only if the models are very similar (pd<=0.10). A 2 pt claim
(the size of most fusion/calibration deltas) needs roughly
**3,000-4,000 paired clips** at realistic pd=0.15-0.20. This is the
strongest argument for the T1 size: not the CI on one number, but
the ability to tell two configurations apart. Note pd grows when
comparing across modalities (face-only vs fused) — budget pd=0.25-0.30
there (2 pt then needs ~4,900-5,900 clips at 80% power; see CSV).

Caveat: McNemar n is also iid. With actor clustering, inflate by the
design effect of Section 4, or use a cluster-bootstrap paired test
(resample actors, recompute delta) and size by simulation once pilot
per-actor deltas exist.

## 3. Per-class recall

Balanced 6-class (NEU/HAP/SAD/ANG/FEA/DIS), recall CI half-width:

| recall | +/-10 pt | +/-7.5 pt | +/-5 pt | +/-3 pt |
|---:|---:|---:|---:|---:|
| 0.50 | 97/class (582) | 171 (1,026) | 385 (2,310) | 1,068 (6,408) |
| 0.70 | 81 (486) | 144 (864) | 323 (1,938) | 897 (5,382) |
| 0.80 | 62 (372) | 110 (660) | 246 (1,476) | 683 (4,098) |

At 3,000 balanced clips (500/class), per-class recall CI is about
+/-4 pt at recall 0.70. Rare/confusable classes (FEA, DIS) will sit
below 0.70 recall, so their CIs are wider; report per-class CIs, not
just point recalls. If a corpus is unbalanced, the smallest class
sets the precision — subsample to balance or weight and say so.

## 4. Actor clustering: the correction that dominates

Design effect DEFF = 1 + (m-1)*ICC, effective n = n / DEFF, where
m = clips per actor and ICC = intra-actor correlation of correctness
(some actors are simply easier/harder for the model). ICC for emotion
correctness is unmeasured in Mimic; 0.01-0.05 is the planning range,
0.10 is a stress case. **Measure ICC from existing per-actor results
before finalising T1/T2 sizes** (one-way random-effects ANOVA on
correctness, or beta-binomial fit).

Effective n and CI half-width at p=0.761:

| scenario | ICC=0.01 | ICC=0.02 | ICC=0.05 |
|---|---:|---:|---:|
| current 902 / 11 actors (m=82) | n_eff 498, +/-3.94 | 344, +/-4.78 | 179, +/-6.75 |
| 3,200 / 40 (m=80) | 1,788, +/-2.03 | 1,240, +/-2.45 | 646, +/-3.44 |
| 3,200 / 80 (m=40) | 2,302, +/-1.78 | 1,798, +/-2.03 | 1,085, +/-2.63 |
| MEAD-like 3,600 / 60 (m=60) | 2,264, +/-1.80 | 1,651, +/-2.12 | 911, +/-2.88 |
| Emozionalmente-like 6,902 / 431 (m=16) | 6,001, +/-1.10 | 5,308, +/-1.17 | 3,942, +/-1.36 |
| T2 2,400 / 60 (m=40) | 1,727, +/-2.07 | 1,348, +/-2.35 | 814, +/-3.05 |
| T2 3,600 / 30 (m=120) | 1,644, +/-2.12 | 1,065, +/-2.65 | 518, +/-3.86 |

Consequences:

1. The current "+/-2.8 pt" understates uncertainty. At ICC=0.02 the
   honest half-width is ~+/-4.8 pt. That, plus acted-vs-live domain
   shift, is sufficient to explain "number vs perceived quality"
   mismatch without any bug.
2. Doubling clips per actor barely helps; doubling actors helps
   almost linearly. 3,600 clips from 30 people is *worse* than 2,400
   from 60 people at every ICC>0.
3. Many-actor corpora (crowdsourced, small m) are statistically
   precious: Emozionalmente keeps +/-1.36 pt even at ICC=0.05.

### Estimator: cluster bootstrap

Report CIs by resampling **actors** with replacement (keep all clips
of a resampled actor; 2,000+ resamples; percentile or BCa interval).
For paired deltas, resample actors and recompute the delta. Also
report: n clips, n actors, m, estimated ICC, DEFF, n_eff. Simulation
(`cluster_coverage_simulation.csv`, beta-binomial actor effects,
2,000 reps): at 11 actors/m=82/ICC=0.02, clip-level Wilson covers the
truth only 79.5% of the time (nominal 95%); actor-cluster-robust SE
covers 92.3%. At ICC=0.05 clip-level coverage collapses to 62.4%.
Cluster methods need >=30 actors to behave; below that, intervals are
wide *and* approximate — another reason for the >=30-actor floor,
with >=60 preferred.

## 5. Derived targets

### T1 (corpus certification)

- Audio branch: >=4,300 clips from >=100 actors (small m) gives
  +/-1.5 pt even at p=0.5 iid, and survives ICC=0.05 if m<=16
  (n_eff>=2,460, +/-1.7 pt at p=0.761). Emozionalmente alone
  (6,902/431) satisfies this; see corpus survey.
- Audio-visual fusion: no licence-clean AV corpus of that shape
  exists (survey). A 3,600-clip / 60-actor AV set gives iid +/-1.42 pt
  but cluster-honest +/-1.8 to +/-2.9 pt (ICC 0.01-0.05). State it
  that way; do not quote the iid number. Prefer more actors with
  fewer clips each when subsampling (e.g. 60 actors x 40 clips beats
  30 x 80 at equal n).
- Paired deltas: budget >=3,000 paired clips to resolve 2 pt at
  pd=0.15; if only ~900 clips are available, pre-register that only
  >=5 pt deltas are decidable and treat smaller deltas as noise.

### T2 (live collection, see docs/t2-live-collection-protocol.md)

- Recruit **60 participants** (floor 48), ~40 scored clips each =
  ~2,400 clips. Cluster-honest CI ~+/-2.1 to +/-3.1 pt (ICC
  0.01-0.05). That is the right precision for a live-domain number:
  the live-vs-acted gap is expected to be several points, so +/-2-3 pt
  decides the question that matters.
- 30 participants x 120 clips is explicitly rejected: same clip count
  as 60x60, far worse precision, worse demographic coverage.
- Per-class: 2,400 balanced = 400/class, recall CI ~+/-4.5 pt at
  recall 0.70 (iid; wider clustered). Acceptable; FEA/DIS reported
  with CIs.
- Calibrated vs uncalibrated is a **within-person paired** contrast
  (half the clips each way, counterbalanced): pairing removes actor
  variance, so 60 people x 20 paired clips resolves ~3-4 pt
  calibration effects at pd=0.15-0.20 (1,200 pairs; interpolate
  Section 2). If calibration effect is the headline claim, raise to
  80 participants.

## 6. What to measure next (cheap, before collecting anything)

1. ICC of correctness per actor on existing CREMA-D/RAVDESS runs.
2. pd for the main paired contrasts (face vs audio vs fused;
   calibrated vs not) on existing runs.
3. Per-actor accuracy spread (min/median/max) — if a few actors drive
   the mean, T2 recruitment must stratify, not just count heads.
Then re-run this script with measured ICC/pd and lock T1/T2 sizes.
