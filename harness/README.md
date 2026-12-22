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

Acted-emotion accuracy is a relative comparison baseline (weight
changes, representation swaps such as GNM expression parameters,
face+voice fusion), not a real-world performance claim.
