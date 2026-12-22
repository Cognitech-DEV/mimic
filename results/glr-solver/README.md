# GLR -> GNM expression solver (2026-12-23)

Alternating least squares: 2D similarity transform + expression
coefficients (350 free dims, tongue/iris locked, ridge prior,
variance-weighted, precomputed Cholesky). Identity fixed at mean.
Scripts: harness/glr_expression_solver.py, glr_solver_eval.py.
480 RAVDESS clips x 3 frames, GLR fp16, center-crop input.

- Reprojection error 10.7 px mean (p95 19.8) at 448 input. Known
  causes: identity not fitted, weak-perspective similarity instead of
  full pose, center crop instead of ROI alignment. Solver v2 targets
  per-person identity fit + pose.
- Solve time 122 ms/frame host CPU (Python; Kotlin port with
  precomputed factorization should be far below GLR inference).
- Emotion LOAO from expression mean+peak features: 52.1% (50 dims),
  59.4% (100), 61.0% (200) vs MediaPipe blendshape baseline 51.5%.
  FEAR recall 28/64 from face alone (blendshape path: 1/64) — the
  dense-landmark expression representation carries fear signal that
  52 blendshapes miss.
