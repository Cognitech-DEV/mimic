# Data protocol: licence tiers, corpus roles, validation

## Licence tiers (Kiji, 2026-12-26)

Goal: **Mimic's own research output ships under MIT.** Every dataset,
model and dependency is therefore classified before use; the audit
table with evidence is [license-policy.md](license-policy.md).

- **Tier A — permissive with attribution** (CC BY, CC0, MIT, Apache,
  BSD class): may train shipped weights, may be redistributed as
  aggregates/derived results, attribution recorded in `NOTICE` /
  `THIRD_PARTY_NOTICES.md`. Current: Emozionalmente (CC BY 4.0),
  EmoDB (CC BY 4.0).
- **Tier B — test-only** (NC, SA, research-only, or otherwise
  restricted terms): certification / test / research reference only.
  **Never trains shipped weights**, derived data (clips, fixtures,
  features) never enters this repo, aggregate metrics may be reported
  with attribution. Current: RAVDESS (CC BY-NC-SA), CaFE
  (CC BY-NC-SA), OGVC (research-only), MEAD (NC Terms).
- **Unverified licence = not downloaded, not used.** A corpus enters
  a tier only after its licence text is read on an official record;
  secondary indexes do not count.
- CREMA-D (ODbL 1.0 + DbCL 1.0) is adjudicated in
  [license-policy.md](license-policy.md); until/unless it is clean
  Tier A under a strict MIT-output reading, it is handled as Tier B
  for shipped-weight purposes (dev/test/regression use continues).

A shipped weight's training set must be Tier A end-to-end (data,
pretrained encoder, and feature extractor). Any Tier B influence on a
shipped artifact — including fine-tuning from Tier B-trained weights
— disqualifies it from the MIT claim until retrained clean.

## Roles
- **RAVDESS** (Tier B, CC BY-NC-SA, local only): research,
  calibration design, hyperparameter tuning, LOAO model selection.
  Aggregate metrics only in repo.
- **CREMA-D** (ODbL/DbCL, attribution; Tier B for shipped weights,
  see above): development / regression / consumed-validation pool.
  Its 91 actors are statistically consumed; it is no longer
  untouched held-out data (see rsi-protocol.md T1).
- **T1 certification corpora** (Emozionalmente, EmoDB, CaFE, ...):
  frozen-configuration, one-shot certification per
  [rsi-protocol.md](rsi-protocol.md); tier rules above govern what
  may train vs only test. Inventory and consumption state:
  `results/sample-expansion/t1-download-ledger.md`.

## Procedure per adopted configuration
1. Freeze config on RAVDESS (features, classifier, fusion weight).
2. Extract same features on CREMA-D (GLR expression + audio).
3. Report: RAVDESS LOAO, CREMA-D accuracy, gap, per-class.
   6-class mapping (CREMA-D has no SURPRISE; NEU/HAP/SAD/ANG/FEA/DIS).
4. A config is "adopted" only with both numbers. Target 80%
   requires dev LOAO >=80% and validation gap reported; final
   claim needs validation number, not dev number.

## Current state
- Blendshape path validated: 61.6% -> 44.7% (-17pt), NEUTRAL
  recall 0% defect found (results/cross-corpus/).
- GNM expression path: CREMA-D GLR extraction not yet run — next
  validation step for the 75.4% GB-cal-fusion config.

## Dual-number target (Kiji, 2026-12-23)
Target: dev LOAO >=80% AND validation gap <=15pt. Validation v2
uses untouched CREMA-D actors (1001-1010 were used for diagnosis,
no longer pure held-out). Each validation round consumes its actor
set; rotate to fresh actors for the next frozen config.
