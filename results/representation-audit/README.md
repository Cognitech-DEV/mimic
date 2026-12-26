# Phase 1 representation audit — 2026-12-26

Question (docs/research-direction.md Phase 1): does semantic readout
(OpenXR 68) or shared-identity fitting beat the phase-1 ALS 383 PCA
representation on population accuracy and identity probe, under
identical protocol?

![Population accuracy and identity probe](representation_audit.png)

## Verdict

**Gate passes via B (shared identity), not via A (semantic readout).
Phase 2 is justified, with a sharper question.** B beats B1 on
population face accuracy by +11.3 pt dev / +10.0 pt val* and on
identity probe (92.8% vs 97.0% top-1, chance 1.25%), and beats B0
MediaPipe on both. The OpenXR Mapper consistently trades emotion
accuracy for identity invariance at every solver level (probe drops
15-30 pt, face accuracy drops 3-5 pt) with our solver's coefficient
distribution; whether that trade persists on true GMR/Fitter
coefficients is exactly what Phase 2 must answer, together with
whether GMR identity (no neutral enrollment) matches B's
neutral-fitted identity.

## Arms and protocol

Script: `harness/representation_audit.py` (extract + eval), run on
pop-os (`nice -n 10`, CI runners idle). Cached GLR landmarks only;
no GLR re-run, no Android work.

| Arm | Representation |
|---|---|
| B0 | MediaPipe 52 blendshapes (cached mean/peak/std) |
| B1 | Phase-1 ALS 383 PCA, mean identity, ridge=30 (cached) |
| A | B1 -> official OpenXR Mapper 68 |
| B1r | Re-solved mean-identity, correctly scaled ridge |
| A2 | B1r -> OpenXR Mapper 68 |
| B | Solver v2: per-actor shared identity + weak-perspective full-rotation pose -> 383 PCA |
| B_openxr | B -> OpenXR Mapper 68 |
| Ablations | B eye-only / lower-only / top25-per-region / trunc250 |

Mapper: `google/gnm-expression-mapper-v4` (Hugging Face, Apache 2.0),
revision `90363294a9c1d3cefc2e983c6ab9e75ae34d178f`,
`v4_0/tflite/gnm_head_pca_to_openxr/model.tflite` sha256
`3ad858ea7c74dc6f01af3a76f442717d99de555d19616254a2271d0b5df97ea1`,
verified against the repo's own `checksums.sha256` before transfer
to pop-os. The 8 `eyes_look_*` gaze channels are identically zero
(verified); the 5 tongue channels output ~0 because our solver locks
tongue input dims to zero, so tongue articulation is unmeasured in
all OpenXR arms.

Solver v2: identity = head_000..059 (eye/teeth identity fixed at
mean), estimated per actor from that actor's NEUTRAL clips only,
frozen, never written to any output; expression per frame;
weak-perspective pose with full 3D rotation (head joint only; neck/
eye joints and skinning ignored), Gauss-Newton; expression design
uses the model-space xy basis (z-components enter via pose/depth
only) — a stated approximation. Lambdas (expr 3e-3, id 1e-3, expr
during identity fitting 1e-2) were calibrated before the run by
held-out-landmark reprojection on train-pool actors (fit 80% of
landmarks, score 20%; no emotion labels): identity fitting cut
held-out reprojection 6.58 -> 4.37 px.

Protocol: CREMA-D train actors 1001-1080 (6,540 clips), 5-fold
actor-grouped CV = dev; actors 1081-1091 (902 clips) = val*
(consumed in phase 2, not a zero-tuning claim). Cross-corpus:
CREMA-D train -> RAVDESS (352 clips, 8 actors) and RAVDESS ->
CREMA-D val*, common 6 classes (RAVDESS calm/surprised excluded;
01/03/04/05/06/07 -> NEUTRAL/HAPPY/SAD/ANGRY/FEAR/DISGUST).
Population (no enrollment calibration) primary; enrolled
(per-actor neutral mean subtraction + actor_scale, neutral clips
only, leave-one-out on neutral clips) secondary. **Caveat on the
population label for B arms:** B's identity is fitted from the
actor's neutral clips, i.e. enrollment information enters the
representation itself; "population" for B means no feature-level
calibration on top. A zero-enrollment B (identity from the test
clip alone) was not run. Features clip mean+peak for all arms
(std dynamics as secondary row). Classifier frozen for all arms:
HistGradientBoosting (150 iter, lr 0.08, 15 leaves, top-200 variance
features selected inside each training fold). Audio frozen: rich
161-d functionals in-corpus, 33-d cross-corpus (only common set),
logreg, log-linear fusion w=0.5. One train clip has no MediaPipe
face (B0 train n=6,539). Acted-corpus numbers are relative
baselines, not real-world accuracy.

## Population results (primary, %)

Audio-only (rich): dev 57.5 / val* 43.3.

| Arm | face dev | face val* | fused dev | fused val* | probe all | probe neutral |
|---|---|---|---|---|---|---|
| B0 MP52 | 57.4 | 57.7 | 70.1 | 65.9 | 93.0 | 94.3 |
| B1 ALS383 | 52.7 | 55.0 | 68.2 | 60.6 | 97.0 | 98.4 |
| A B1->OX68 | 48.2 | 52.1 | 66.3 | 56.5 | 81.9 | 84.2 |
| B1r rescaled | 52.8 | 55.2 | 68.8 | 61.8 | 97.8 | 97.9 |
| A2 B1r->OX68 | 50.1 | 51.8 | 67.3 | 59.1 | 82.2 | 86.1 |
| **B shared-id** | **64.0** | **65.0** | **76.3** | **68.9** | 92.8 | 91.1 |
| B->OX68 | 59.4 | 57.4 | 73.2 | 63.3 | **63.0** | **60.6** |
| B eye-only | 55.8 | 52.1 | 73.0 | 62.6 | — | — |
| B lower-only | 59.3 | 61.0 | 72.6 | 65.3 | — | — |
| B top25/region | 63.9 | 64.9 | 76.6 | 68.6 | — | — |
| B trunc250 | 64.0 | 65.0 | 76.3 | 68.9 | — | — |

Probe: actor-ID top-1 from clip features, stratified 5-fold over
clips, 80 actors, chance 1.25%. Every representation leaks identity
far above chance; B_openxr leaks least by a wide margin.

Dynamics secondary row (mean+peak+std, population face dev/val*):
B0 58.0/56.9, B1 55.5/56.2, A2 52.1/54.5, B 65.6/67.0,
B_openxr 60.5/57.6. Std helps B by ~+1.7 pt face dev.

NEUTRAL proxy (population): B recall dev 58.1 / val* 62.9, false
alarm rate 8.4 / 6.0%; B1 recall 38.4 / 56.1, false alarms
9.7 / 16.6%; B0 recall 38.9 / 40.2, false alarms 7.1 / 5.2%.
Full streaming sensory protocol not run (offline clip audit; the
sensory harness measures a live protocol this phase froze).

## Enrolled results (secondary, %)

Audio-only (rich, neutral-normalised): dev 62.9 / val* 56.7.

| Arm | face dev | face val* | fused dev | fused val* |
|---|---|---|---|---|
| B0 | 70.2 | 70.5 | 80.5 | 75.6 |
| B1 | 68.7 | 67.4 | 80.8 | 76.3 |
| A | 58.6 | 48.6 | 76.4 | 67.9 |
| B1r | 69.3 | 71.3 | 81.7 | 77.5 |
| A2 | 60.6 | 58.9 | 76.6 | 71.2 |
| B | 71.0 | 71.0 | 81.8 | 78.8 |
| B_openxr | 64.1 | 63.8 | 77.6 | 72.3 |
| B top25/region | 70.7 | 70.5 | 82.1 | 79.5 |

Enrollment still adds ~+7 pt face dev on top of B: identity fitting
does not make neutral calibration redundant.

## Cross-corpus (face / fused, %)

| Arm | CRE->RAV pop | RAV->CRE pop | CRE->RAV enr | RAV->CRE enr |
|---|---|---|---|---|
| B0 | 53.7 / 43.8 | 46.6 / 41.5 | 78.4 / 76.7 | 51.3 / 52.8 |
| B1 | 61.9 / 48.3 | 38.8 / 38.6 | 77.0 / 80.1 | 43.0 / 46.0 |
| A | 58.5 / 38.9 | 36.5 / 36.5 | 66.5 / 69.0 | 35.3 / 37.4 |
| B1r | 60.2 / 50.0 | 37.6 / 41.7 | 74.4 / 78.4 | 40.1 / 41.5 |
| A2 | 56.5 / 40.6 | 37.6 / 37.7 | 72.4 / 74.7 | 41.6 / 43.5 |
| B | **73.6 / 67.1** | 45.9 / 43.0 | 74.7 / 77.6 | 41.2 / 41.5 |
| B_openxr | 69.6 / 61.9 | 42.0 / 40.0 | 72.4 / 75.6 | 40.7 / 43.4 |
| B top25 | **74.2** / 61.9 | **47.6 / 44.2** | 75.6 / 76.4 | 43.0 / 45.5 |

Population fused cross-corpus is dragged down by audio transfer
(33-d audio CRE->RAV 25.9%, RAV->CRE 22.2% population); face-only is
the readable cross-corpus signal. RAV->CRE trains on 352 clips /
8 actors; treat as directional only.

## Fit quality and coefficient scale

| | B1 | B1r | B |
|---|---|---|---|
| Reprojection CREMA-D (px, 448 ROI) | 6.73 | 5.17 | **4.03** |
| Reprojection RAVDESS (px) | 11.11 | 5.58 | **4.72** |
| Coefficient RMS CREMA-D | 6.3e-6 | 0.067 | 0.048 |
| OpenXR out mean/std/max | .005/.011/.075 | .020/.052/.431 | .016/.040/.351 |

**Phase-1 ridge scale error, quantified:** ridge=30 against Gram
diagonals of order 1e-7..1e-3 shrank cached coefficients to RMS
6.3e-6, five orders below PCA units. Arm A therefore feeds the
mapper a near-zero input and returns its near-neutral constant
(max output 0.075, the zero-input response). B1's classifier was
using matched-filter responses, not coefficients — rescaling alone
(B1r) does not change population emotion accuracy (52.8 vs 52.7
dev), but it is what makes the mapper arms meaningful at all
(A2 > A everywhere) and cuts reprojection error.

## Findings

1. **Shared identity is the lever.** B is the first arm to beat
   MediaPipe population face accuracy, by +6.6 pt dev / +7.3 pt
   val*, and cross-corpus CRE->RAV face by +19.9 pt over B0.
   Identity separation, disabled in phase 1, was the hole.
2. **Semantic readout trades emotion for invariance** with solver
   coefficients: B->OX68 probe 92.8 -> 63.0, face dev 64.0 -> 59.4.
   Either the mapper discards affect-relevant signal by design
   (animation semantics), or our coefficient distribution
   (RMS 0.048, ridge-shrunk, xy-design approximation) is off the
   mapper's GMR/Fitter training distribution. Phase 2 disambiguates.
3. **Identity leakage is everywhere.** Even B_openxr probes at
   63.0% vs 1.25% chance. Expression style itself is identifying;
   "identity-invariant" is a direction, not a state any arm reaches.
4. **75 dims suffice:** top25-per-region matches full B population
   and enrolled; eye-only and lower-only each carry partial signal
   (55.8 / 59.3 dev), neither alone reaches B.
5. **Enrollment is not redundant** after identity fitting (+7 pt),
   and B's population numbers already consume neutral-clip
   enrollment for identity. Both facts must travel with the B
   numbers wherever they are quoted.

## Gate verdict

Phase 1 gate (research-direction.md): A or B beats B1 on population
accuracy and identity probe -> hypothesis alive, Phase 2 justified.
**B does both; gate passes.** Phase 2 (official GLR vit_large + GMR
+ Fitter teacher on Colab) is justified to answer: (i) does
GMR/Fitter identity without neutral enrollment match B, (ii) does
the mapper trade persist on in-distribution coefficients, (iii)
does the teacher beat B0 population/cross-corpus (the Phase 2
falsification gate). No classifier weights are published from this
audit: all models are CV fold instances and no configuration is
adopted; weights publishing applies when a configuration is adopted.

Data: `metrics.json` / `metrics.csv` (all arms/conditions),
`extract_cremad.json` / `extract_ravdess.json` (fit quality).
Per-clip features (201 MB) stay on pop-os
(`~/mimic-harness/representation_audit_out/`), not in git.

## Zero-enrollment B variants — 2026-12-27

Follow-up (Kiji-approved): how much of B's gain depends on identity
being fitted from the actor's neutral clips? Script:
`harness/representation_audit_zero_enroll.py`, pop-os cached GLR
landmarks, 4 shards at low priority under CI load. Identical
protocol/classifier/features/lambdas/identity subset as above; no
per-variant tuning. Reference arms B0/B1/B/B_openxr re-evaluated in
the same run and reproduce the numbers above exactly. Batched solver
verified numerically identical to SolverV2 on a clip (coeff max diff
~1e-13). Pre-registered variants, identity from the test clip alone:

- **B_self**: all clip frames.
- **B_head**: first 10 frames (cache has no fps; ~first quarter).
- **B_calm**: lowest-motion quartile of frames (min 8), no labels.
- Each also read out through the OpenXR Mapper (`*_openxr`).

![Zero-enrollment variants](representation_audit_zero_enroll.png)

Population results (%; audio-only dev 57.5 / val* 43.3 as above):

| Arm | face dev | face val* | fused dev | fused val* | probe all/neutral | CRE->RAV face | RAV->CRE face |
|---|---|---|---|---|---|---|---|
| B0 MP52 | 57.4 | 57.7 | 70.1 | 65.9 | 93.0 / 94.3 | 53.7 | 46.6 |
| B1 ALS383 | 52.7 | 55.0 | 68.2 | 60.6 | 97.0 / 98.4 | 61.9 | 38.8 |
| B_self | 55.5 | 57.2 | 69.8 | 64.3 | 94.4 / 95.7 | 65.9 | 42.9 |
| B_head | 56.5 | 61.4 | 71.4 | 66.5 | 95.1 / 96.2 | 62.2 | 42.2 |
| B_calm | 56.7 | 58.4 | 70.8 | 67.0 | 95.3 / 96.9 | 65.1 | 48.3 |
| **B (neutral-id)** | **64.0** | **65.0** | **76.3** | **68.9** | 92.8 / 91.1 | **73.6** | 45.9 |
| B_self->OX68 | 54.1 | 54.8 | 69.9 | 61.6 | 78.0 / 82.0 | 62.2 | 41.4 |
| B_head->OX68 | 54.0 | 54.3 | 69.7 | 62.4 | 75.3 / 76.6 | 58.2 | 43.6 |
| B_calm->OX68 | 53.7 | 53.4 | 70.4 | 61.2 | 76.3 / 80.3 | 61.9 | 42.5 |
| B->OX68 | 59.4 | 57.4 | 73.2 | 63.3 | **63.0 / 60.6** | 69.6 | 42.0 |

Reprojection (px, CREMA-D / RAVDESS): B_self 4.05 / 4.46, B_head
4.21 / 4.69, B_calm 4.15 / 4.60, vs B 4.03 / 4.72, B1 6.73 / 11.11.
Fit quality is nearly enrollment-independent; downstream accuracy
is not. Dynamics (mean+peak+std) face dev/val*: B_self 58.2/58.8,
B_head 59.2/61.8, B_calm 58.8/60.8. Enrolled secondary: variants
reach face dev 69.5-69.9 / fused 80.7-81.3, close to B enrolled
71.0 / 81.8 — feature-level neutral calibration recovers most of
the identity-quality gap. NEUTRAL recall (population dev) collapses
from B's 58.1% to 36.5-44.2% for the variants (false alarms similar,
7.8-8.1%): clip-fitted identity makes neutral clips read as
expressive.

**Verdict: zero enrollment keeps only about a quarter to a third of
B's gain.** Face dev gain over B1 is +11.3 pt for B; B_self keeps
25%, B_head 34%, B_calm 35% (val* retention 22/64/34% — B_head's
val* is not corroborated by dev or cross-corpus and val* is
consumed, so do not read it as a win). No variant beats B0 MediaPipe
on population face dev; fused dev B_head 71.4 / B_calm 70.8 edge B0
70.1 only via audio. Cross-corpus CRE->RAV face retains a similar
fraction (62-66 vs B1 61.9, B 73.6). Identity probe gets *worse*
than B (94.4-95.3 vs 92.8): identity estimated from an expressive
clip is contaminated by that clip's expression, and the resulting
coefficients are more actor-identifying, not less. The absorption
diagnostic (mean-block norm by emotion) shows no shrinkage vs B
(e.g. NEUTRAL 0.92 B vs 0.96-1.06 variants) — the failure is not
identity eating the mean expression; it is identity/expression
cross-contamination shifting the coefficient distribution per clip.
OpenXR readout trades as before (probe 75-78, face ~54).

Implication: the identity lever is real but enrollment-bound with
our solver. A single expressive clip does not identify identity
separately from expression under this model/prior — which is
precisely the identifiability question Phase 2's GMR (learned
feed-forward identity from appearance, no enrollment) must answer.
B's population numbers must continue to be quoted with the
neutral-enrollment caveat; zero-enrollment B is roughly B0-level
fused, below B0 face-only.

Data: `metrics_zero.json` / `metrics_zero.csv`,
`extract_zero_cremad.json` / `extract_zero_ravdess.json`.
Per-clip features stay on pop-os
(`~/mimic-harness/representation_audit_out/feats_zero_*.npz`).
No weights published (CV fold models, no adopted configuration).
