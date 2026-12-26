# AI research plan

> **Superseded as direction 2026-12-26** by
> [research-direction.md](research-direction.md): the loop discipline
> below still applies inside a phase, but phases, gates, metrics and
> the frozen list are defined there.

## Rule (Kiji, 2026-12-23)

When a planned experiment group finishes and the target is still
not met, do not stop and do not repeat the same method harder.
Enter the AI research loop:

1. **Diagnose**: per-class errors, confusion pairs, which dimension
   (accuracy/speed/cost) blocks. Write the failure mode in
   results/DECISIONS.md before proposing fixes.
2. **Hypothesize**: at least three candidate methods from different
   families (representation / temporal / fusion / classifier /
   data / calibration), each with expected gain and cost.
3. **Matrix**: add cells to the experiment matrix; one factor at a
   time against current best; interactions only where theory
   predicts them.
4. **Run cheapest first**: cached-feature cells before new
   extraction; extraction before new model training.
5. **Pareto gate**: adopt only non-dominated cells (Lean-verified
   logic). Negative results are archived, not deleted.
6. **Repeat** until target met or two consecutive loops yield
   <1 pt total — then escalate to Kiji with the evidence and the
   remaining options (more data, bigger model, target revision).

Anti-patterns: tuning on test actors, reporting train accuracy,
single-number claims without dimensions, deleting failed cells.

## Theory research queue (no code dependency)

1. **Emotion representation**: discrete 7-class vs dimensional
   (valence/arousal) vs AU-composition — which target matches the
   signal? FEAR/SAD confusion may be label geometry, not features.
2. **Temporal dynamics**: onset/apex/offset phase features,
   derivative statistics, attention pooling over windows vs
   mean+peak; literature on expression dynamics classification.
3. **Cross-modal fusion theory**: late log-linear vs early concat
   vs cross-attention; reliability estimation; missing-modality
   training (modality dropout) for robustness dimension.
4. **Calibration theory**: identity/expression disentanglement
   quality as precondition for neutral subtraction (our negative
   result); adaptive baseline convergence proofs/bounds.
5. **Micro-expression**: recorded exploration (DECISIONS 2026-12-23),
   gated on fps + noise floor.
6. **Gaze/head-pose as context**: emotion-conditioned gaze patterns,
   kappa-angle calibration error bounds.
7. **Quantization**: mixed-precision sensitivity analysis for GLR
   int8 (which layers tolerate it), activation calibration theory.
8. **Evaluation validity**: acted (RAVDESS) vs spontaneous emotion
   gap; LOAO vs LOSO protocols; what 80% on acted data does and
   does not claim. Required before any paper claim.
9. **Solver theory**: identifiability of identity vs expression
   from 2D landmarks; regularization path; uncertainty propagation
   from GLR variance to coefficient covariance.
10. **Lip-reading transfer**: which L2 signals the emotion work
    validates that lip reading reuses (lip strain, phase, sync).

## Alternating academic / engineering loops (Kiji, 2026-12-23)
The AI research alternates: one academic group (representation,
temporal, fusion, calibration theory) then one engineering group
(preprocessing, solver, inference, pipeline), repeat. Final goal
is high speed AND high accuracy jointly — Pareto frontier, not
one at the expense of the other. Engineering cells E1-E7 in matrix.

## Pair-completion decision rule (Kiji, 2026-12-23)
Adoption / direction decisions are made only after BOTH groups of
an academic+engineering pair complete, never after one side alone.
A method that looks best after the academic group may be dominated
once the engineering group lands (and vice versa); deciding early
risks locking in a non-optimal path. Each pair ends with a joint
Pareto review, then the next pair is designed.
