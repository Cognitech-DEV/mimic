# Experiment matrix — target 80% fused accuracy

Multi-factor design; each cell changes one factor against the
current best configuration. Done cells carry LOAO accuracy (480
clips, 8 actors) and cost. Pending cells name their blocking input.

Current best: GNM expression face (61.0%) + audio fusion w0.5 =
72.5%. Gap to 80%: 7.5 pt. Expected contributors, in order:
temporal full-window features (T2), solver v2 identity+pose (S2,
also unlocks calibration C2), L2 head-pose/gaze/AU features
(L1-L3), classifier (M2). No single cell is expected to close the
gap; the matrix exists to measure each contribution and interaction
(e.g. C2 x S2, T2 x F2) instead of guessing.

Time axis tracked per cell: feature extraction ms/frame, solve ms,
decision latency (window), cold-start curve (system-eval).
