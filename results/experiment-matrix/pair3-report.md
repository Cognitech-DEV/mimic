# Pair 3: domain-robust (academic) + E4/E5 (engineering) — 2026-12-23

Dual-number target (Kiji): dev LOAO >=80% AND validation gap <=15pt.
Validation v2: CREMA-D actors 1011-1015 (410 clips, untouched;
subset pre-registered before any v2 result, 1016-1020 reserved for
the next round; 1001-1010 consumed by diagnosis). CREMA-D
attribution: Cao et al. 2014, ODbL 1.0 / DbCL 1.0.

## Academic: amplitude invariance + audio normalization (dev LOAO)

RAVDESS 480 clips / 8 actors, GNM full-window mean+peak, GB cal
in-fold select 200, leave-self-out neutral calibration, log-linear
fusion sweep. Face variants: F0 baseline, F1 direction (per-block
L2-normalized), F1b direction+log-norms, F2 intensity augmentation
(scale 0.4/0.7/1.4 in training folds), F3 per-actor scale (divide
by neutral-clip feature scale, shrinkage-pooled). Audio variants
(33d logreg): A0 baseline (2 dims neutral-subtracted), A1 all dims
neutral-subtracted, A2 A1 + per-speaker scale, A3 shape-only
(absolute-level dims dropped).

| config | face | audio | fused w0.4 | w0.5 | w0.6 |
|---|---|---|---|---|---|
| F0 + A0 (baseline) | 69.0% | 51.5% | 76.7% | 77.5% | 75.8% |
| F1 direction + A2 | 67.5% | 59.6% | 78.8% | 79.6% | 77.1% |
| F2 intensity-aug + A2 | 65.8% | 59.6% | 79.8% | 77.7% | 74.4% |
| **F3 actor-scale + A2** | **69.6%** | **59.6%** | 79.4% | **80.6%** | 79.6% |
| F3 + A3 shape-only | 69.6% | 43.3% | 73.8% | 72.1% | 72.1% |

Findings (dev only):
- Audio per-speaker normalization is the big dev win: 51.5 ->
  59.6% (+8.1pt). Shape-only A3 destroys audio (43.3%): absolute
  level carries dev signal even if it does not transfer.
- Face direction features cost dev face accuracy (67.5 vs 69.0);
  intensity augmentation also costs face (65.8) and does not fix
  the normal-intensity split (66.0% vs baseline 67.6% on normal,
  65.6 vs 70.5 on strong). F3 per-actor scale is the only face
  variant that helps dev (69.6%).
- Frozen for validation, selected on dev only: F3 + A2, w0.5.
  Dev fused 80.6% crosses the dev half of the dual target, with
  best-of-many-combinations selection bias noted (30 combos swept;
  treat 80.6 as optimistic by ~1pt).

## Validation v2 (frozen, zero tuning on v2)

Trained on RAVDESS 6-class subset, evaluated on CREMA-D
1011-1015, 410 clips, solver reproj 5.1px, 37.7 frames/clip.

| config | face | audio | fused w0.5 frozen | dev fused | gap |
|---|---|---|---|---|---|
| baseline F0+A0 | 41.5% | 25.1% | 33.9% | 77.5% | -43.6pt |
| robust F3+A2 | 41.2% | 24.4% | **39.0%** | 80.6% | **-41.6pt** |

Per-class fused robust: ANGRY 33/70, DISGUST 21/70, FEAR 2/70,
HAPPY 44/70, NEUTRAL 59/60, SAD 1/70. Face predictions still
collapse to NEUTRAL (250/410); A2 audio predictions collapse to
NEUTRAL too (247/410) instead of FEAR+SAD — normalization moved
the collapse, it did not remove it. FEAR/SAD face signatures do
not transfer at all (3/70, 2/70 face-only).

Verdict: robust config improves validation fused +5.1pt over
baseline on fresh actors and dev crosses 80%, but the gap widened
in absolute terms because dev rose faster. Dual target NOT met:
gap -41.6pt vs <=15pt required. Amplitude/normalization fixes at
feature level are insufficient; the shift is in class-conditional
signatures (acted intensity, sentence articulation), not just
scale. Next academic lever must be data-side (multi-corpus
training with a third corpus as validation, intensity-graded
training data) or representation-side (L2 AU/pose semantics),
not more normalization of the same features.

## Engineering E4: XNNPACK delegate

Host CPU, 30 RAVDESS frames x3 interleaved rounds, median ms.
Absolute values inflated by host throttling/contention during the
run (compare pair-2 uncontended GLR 92ms); ratios are the result.
Phone fps still unverified.

| precision | XNNPACK | threads | median ms | size MB | dev px mean/p95/max |
|---|---|---|---|---|---|
| fp32 | off | 4 | 787.5 | 33.36 | 0 / 0 / 0 |
| fp32 | on | 4 | 199.0 | 33.36 | 0.0000 / 0.0001 / 0.000 |
| fp16 | off | 4 | 776.2 | 16.84 | 0.029 / 0.106 / 0.344 |
| fp16 | on | 4 | 184.7 | 16.84 | 0.029 / 0.106 / 0.344 |

XNNPACK is ~4.0x (fp32) / ~4.2x (fp16) median latency, deviation
nil. Note LiteRT Python already applied XNNPACK by default in
earlier extractions; the Android app now sets it explicitly
(`setUseXNNPACK(true)` on the CPU path, GPU toggle unchanged).

## Engineering E5: fp16 asset in build

`generateGlrFp16` Gradle task runs harness/glr_quantize.py on the
SHA-pinned fp32 asset at build time (never committed); CI installs
python deps. Locally verified byte-identical to the harness fp16
model (16,843,136 B, 103 tensors). fp16 vs fp32 under XNNPACK t4:
184.7 vs 199.0 median ms (-7%), half the size, deviation 0.029px
mean. Runtime no longer silently falls back to fp32 when the
build has python deps; fallback retained with a build warning.

## Joint Pareto review (pair 3 closed)

- Accuracy frontier: robust F3+A2 dev 80.6% / validation 39.0%.
  Dev target crossed, gap target missed by 26.6pt. Do not claim
  80% without the validation number beside it.
- Speed frontier: GLR fp16+XNNPACK is the adopted CPU config
  (4x delegate win, -7% fp16, half size, negligible deviation).
  Solver already 3.4ms (E3); GLR remains dominant, phone GPU
  delegate measurement still owed.
- Cost: enrollment (neutral clips) now load-bearing for both
  modalities (F3/A2); calibration UX is on the critical path.
- Next pair suggestion: academic = data-side domain robustness
  (train on RAVDESS+CREMA-D 1001-1015 consumed actors, validate
  on reserved 1016-1020; or L2 AU/pose features) — feature
  normalization is exhausted; engineering = on-device GLR fps
  (GPU delegate + XNNPACK) to settle replace/augment/drop, or
  E7 incremental window statistics.
