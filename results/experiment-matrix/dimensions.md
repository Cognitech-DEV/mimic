# Result dimensions

Every matrix cell reports all dimensions; a cell missing a dimension
is incomplete, not zero.

| Dimension | Metric | Unit / protocol |
|---|---|---|
| Accuracy | LOAO accuracy, per-class recall, cold-start curve | 480 clips, 8 actors, actor-disjoint |
| Speed | feature extraction, solve, decision stride latency | ms/frame host CPU (relative), phone fps when available |
| Cost (compute) | model size, memory, energy proxy (ms x threads) | MB, MB RAM |
| Cost (data) | calibration seconds required, labeled data needed | s, clips |
| Robustness | modality dropout accuracy, precision deviation | %, px |
| Latency-to-accuracy | time to reach 90% of final accuracy | s from start |

Pareto rule: a configuration is adopted only if it is not dominated
on (accuracy, speed, cost) by the current best. Target: >=80%
accuracy on the Pareto frontier, not accuracy at any cost.

Verification: metric definitions, fusion weight bounds, matrix
completeness and Pareto dominance logic are formalized and proved
in `verification/ExperimentMatrix.lean` (Lean 4). Empirical numbers
remain measurements; Lean proves the bookkeeping cannot silently
misreport them (e.g. accuracy in [0,1], fusion weights sum to 1,
dominated cells never selected).
