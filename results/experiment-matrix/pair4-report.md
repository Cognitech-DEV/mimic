# Pair 4: multi-corpus + L2 semantics (academic) + GLR benchmark prep (engineering) — 2026-12-23

Direction (Kiji): MediaPipe default main path, GNM research path,
cross-domain robustness first. Dual target: dev >=80% AND gap
<=15pt. Train pool: RAVDESS 480 + CREMA-D consumed actors
1001-1015 (1217 clips). Validation: CREMA-D 1016-1020 (404 clips,
untouched, zero tuning, fusion w0.5 frozen). Dev: RAVDESS LOAO
with CREMA-D train pool always in (dev definition changed vs
pair3 — numbers not directly comparable). CREMA-D attribution:
Cao et al. 2014, ODbL 1.0 / DbCL 1.0.

## Academic results (fused w0.5; audio multi-corpus dev 51.7 / val 53.0)

| config | face dev | face val | fused dev | fused val | gap |
|---|---|---|---|---|---|
| GNM F3 | 67.1 | 59.7 | 74.2 | **69.1** | **-5.1pt** |
| blendshape | 67.7 | 54.7 | 73.3 | 61.6 | -11.7pt |
| blendshape+L2 | 68.3 | 57.9 | 74.2 | 64.4 | -9.8pt |
| GNM+L2 | 71.5 | 59.7 | 75.6 | 65.1 | -10.5pt |
| L2 only | 66.5 | 57.2 | 73.8 | 62.6 | -11.1pt |

L2 = AU approximations from blendshapes (mean/peak/asymmetry) +
head pose + gaze aggregates (pose/gaze missing for CREMA-D
1001-1010 train clips, NaN-handled by GB).

Findings:
- Multi-corpus training is the first intervention that actually
  closes the gap: validation fused 39.0% (pair3) -> 69.1% (GNM),
  gap -41.6 -> -5.1pt, inside the <=15pt bound for every config.
  Audio validation 24.4 -> 53.0%: audio signature collapse was a
  training-data problem, not a feature problem.
- Cost: dev fell (80.6 -> 74.2 GNM). Partly definition change
  (mixed pool in every fold), partly real: CREMA-D-heavy pool
  (1217 vs 480) pulls the classifier off RAVDESS signatures.
  Dual target NOT met: gap half passes, dev half fails.
- GNM path now leads on validation (69.1 vs blendshape 61.6),
  reversing pair3 ordering — with in-domain training data the
  denser representation pays. Blendshape+L2 (64.4) remains the
  cheap-path frontier point.
- L2 semantics help blendshape (+2.8pt val) and dev GNM, but
  GNM+L2 validation (65.1) < GNM alone (69.1): L2 block dilutes
  the 200-feature selection. L2-only 62.6% val confirms semantic
  features transfer reasonably.
- Per-class val (GNM fused): NEUTRAL 50/59, HAPPY 53/69,
  DISGUST 51/69, ANGRY 46/69, SAD 46/69, FEAR 33/69. FEAR is
  now the binding class.
- Caveats: 5 configs reported on same validation set
  (multiple comparisons; adoption needs next fresh actor round);
  validation actors 1016-1020 now consumed.

Next academic levers: corpus weighting (upweight RAVDESS to
recover dev without losing val), third corpus, FEAR-focused
features/data, L2 selection-budget fix.

## Engineering: GLR benchmark mode (no device yet)

App benchmark mode landed (commits 8394471/bc271e5/ba10666):
fp16 CPU-XNNPACK vs GPU delegate, sustained fps (trailing 30s),
latency mean/p95, 10s-bucket thermal series, verdict >=10fps
sustained after 60s, logcat `MimicBenchmark` FINAL lines.
Desktop proxy (results/glr-benchmark/): XNNPACK ~4.2x at 4
threads, solver warm ~1.7x; absolute ms inflated by host
contention, ratios only, NOT phone fps. Device verdict owed:
Kiji installs CI APK, runs both paths >=3min, records FINAL
lines + device/SoC. MediaPipe remains default; GNM stays
research path until sustained >=10fps on a mid-range phone.

## Joint Pareto review (pair 4 closed)

- Accuracy frontier: GNM multi-corpus dev 74.2 / val 69.1
  (gap -5.1). Robustness goal achieved; dev target now binding.
- Speed frontier unchanged: blendshape 28.5ms/frame default;
  GLR phone fps still unmeasured, benchmark ready.
- Direction confirmed with amendment: MediaPipe default,
  GNM research path — but GNM is now the validation-accuracy
  leader, so its device gate matters more, not less.
- Next pair suggestion: academic corpus weighting + FEAR;
  engineering on-device benchmark execution (Kiji) or E7
  incremental window statistics.
