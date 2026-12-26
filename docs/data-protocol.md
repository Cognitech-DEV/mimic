# Data protocol: licence provenance, corpus roles, validation

## Licence provenance (Kiji, 2026-12-26, revised same day)

Open-source, non-commercial-intent project. Code is MIT; **weights
inherit upstream data/base licences**, labelled per file in
`weights/`, and every training run publishes weights + model card
there (redistribution check is the only gate). Audit table:
[license-policy.md](license-policy.md).

- **Tier A — permissive with attribution** (CC BY, CC0, MIT, Apache,
  BSD): Emozionalmente, EmoDB (both CC BY 4.0). Weights shareable
  with attribution.
- **Tier B — restricted upstream** (NC, SA, research-only): RAVDESS
  and CaFE (CC BY-NC-SA), CREMA-D (ODbL/DbCL), OGVC/MEAD/ESD
  (research terms). May train; derived weights inherit upstream
  terms and are published only where redistribution is permitted
  (NC-SA: non-commercial same-licence sharing; research-only
  no-redistribution: card marked withheld + reason, aggregates
  only). Raw data / derived fixtures never enter the repo.
- **Unverified licence = not downloaded, not used.**

## Roles
- **RAVDESS** (CC BY-NC-SA, local only): research, calibration
  design, tuning, LOAO selection; derived weights, if published,
  are CC BY-NC-SA.
- **CREMA-D** (ODbL/DbCL): main development / regression /
  consumed-validation pool; its 91 actors are statistically
  consumed, no longer untouched held-out data.
- **T1 certification corpora** (Emozionalmente, EmoDB, CaFE, ...):
  frozen-configuration, one-shot certification per
  [rsi-protocol.md](rsi-protocol.md). Inventory:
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
