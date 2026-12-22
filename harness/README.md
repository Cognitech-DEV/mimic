# Evaluation harness

Closed-loop evaluation of the emotion pipeline against human-labeled
public data. Labels come from the dataset (instructed emotion, rater
validated), never from a model. MediaPipe supplies measurements
(landmarks/blendshapes); the emotion mapping under test is ours.

## Dataset

RAVDESS (Livingstone & Russo 2018), CC BY-NC-SA 4.0. Downloaded locally
by the harness, never committed to this repository and never shipped
with the app. Commercial use requires a separate license from the
dataset owners.

## Flow

1. `download_ravdess.py` - fetch actor speech AV zips from Zenodo
2. `extract_fixtures.py` - MediaPipe Face Landmarker per frame ->
   per-clip mean/peak blendshapes + audio prosody features -> fixture
   JSON (local only, gitignored)
3. Kotlin unit test `RavdessFixtureTest` consumes the fixture when
   present (skips otherwise) and reports accuracy of
   `RuleBasedEmotionEstimator` against dataset labels.
4. `evaluate_loao.py` - leave-one-actor-out comparison of the current
   weights, baseline calibration, and a logistic-regression reference.
5. `voice_rescue.py` - audio-only prosody/MFCC LOAO and face+voice
   fusion weights (does voice rescue FEAR/SAD?).
6. `extract_timeseries.py` + `window_experiments.py` - per-frame
   timeseries extraction, then sliding-window length / fusion scheme /
   compute-cost experiments. Results are recorded in
   `docs/engineering-plan.md`.

7. `visualize_layers.py` - L1/L2 panel visualization on one frame
   (landmarks by region, blendshapes, uncertainty, canonical
   landmarks, Delaunay strain, Voronoi cells, iso-contours, symmetry
   field). Output is derived data: local only, never committed.
   See `results/layer-viz/README.md`.

Run all scripts from this `harness/` directory; data and fixtures stay
in the gitignored `data/` and `fixtures/` folders.

8. `download_cremad.py` + `extract_cremad.py` +
   `validate_cross_corpus.py` - CREMA-D held-out validation:
   download (git-lfs, AudioWAV+VideoFlash), extract blendshape
   fixtures with crowd votes joined, freeze on RAVDESS and evaluate
   cross-corpus on the shared 6 classes.

## Validation corpus

Development uses RAVDESS (above). Held-out validation uses CREMA-D
(ODbL 1.0 / DbCL 1.0, commercial use allowed with attribution):
freeze on RAVDESS, evaluate on CREMA-D without tuning, report the
cross-corpus gap on the shared 6 emotion classes. Protocol and
rationale: `results/DECISIONS.md` (2026-12-23).

Acted-emotion accuracy is a relative comparison baseline (weight
changes, representation swaps such as GNM expression parameters,
face+voice fusion), not a real-world performance claim.
