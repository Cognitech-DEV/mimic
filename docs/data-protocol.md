# Data protocol: RAVDESS research / CREMA-D validation

## Roles
- **RAVDESS** (CC BY-NC-SA, local only): research, calibration
  design, hyperparameter tuning, LOAO model selection.
- **CREMA-D** (ODbL/DbCL, attribution): held-out validation only.
  Never used for tuning, feature selection, calibration fitting,
  or threshold choice. 10 actors / 807 clips downloaded; expand
  only for final validation runs.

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
