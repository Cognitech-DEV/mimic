# Model card: phase-2 pair-2 both_new (weights NOT persisted)

- Status: **no weight file published — artifact was never saved.**
  The pair-2 evaluation trained in memory and archived metrics +
  prediction probabilities only (`phase2_pair2_probs.npz` on the
  dev host; derived predictions, not weights, not committed).
  This is a bookkeeping gap, not a licence withholding: CREMA-D
  ODbL/DbCL would permit sharing with attribution/share-alike
  terms (see `docs/license-policy.md`).
- Config: rich audio (161-dim functionals, LightGBM A7) + face
  temporal-dynamics features, fusion w=0.5, per-actor neutral
  enrollment. Training data CREMA-D actors 1001-1080.
- Metrics: fused dev 83.6% (actor-grouped CV in train pool),
  val* 80.6% on consumed actors 1081-1091 — selection on dev,
  val* consumed, not a clean >=80 claim (`results/phase2-pair2/`).
- Reproduce / re-export: `harness/phase2_pair2_extract.py` +
  `harness/phase2_pair2_eval.py` (pop-os). Under the 2026-12-26
  weights-sharing rule, any re-run must dump weights + this card
  updated with size/SHA-256 in the same commit.
- Licence if exported (inherited, NOT MIT): CREMA-D ODbL/DbCL.
