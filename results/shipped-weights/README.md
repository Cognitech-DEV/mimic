# Shipped-weights validation (2026-12-24)

APK-shipped learned weights (`app/src/main/assets/emotion_classifier.json`,
CREMA-D-only blendshape logreg, trained actors 1011-1015, ODbL/DbCL)
evaluated zero-tuning on fresh, previously unconsumed CREMA-D actors
1021-1025 (410 clips, all scored, 0 no-face). Extraction protocol
identical to pair4: MediaPipe FaceLandmarker, every 2nd frame,
blendshape mean+peak (104 dims), shipped standardization/coefficients
applied verbatim. Script: `harness/shipped_weights_eval.py` (local
harness copy); aggregate numbers only here, no CREMA-D data.

## Result

| metric | value |
|---|---|
| shipped face accuracy | **60.0%** (246/410) |
| research best val (multi-corpus GNM F3 + audio fusion w0.5, actors 1016-1020) | 69.1% |
| difference | **-9.1 pt** |

Audio/fused: not measured — shipped learned weights are face-only;
voice in the app remains rule-based (arousal-led), no learned
audio/fusion weights are shipped. The -9.1pt gap therefore bundles
three differences: face-only vs face+audio fusion, blendshape vs GNM
expression features, and CREMA-D-only (410 clips) vs multi-corpus
training. Validation actors also differ (1021-1025 here vs 1016-1020
for the research number), so this is not a paired comparison.

Per-class recall: HAPPY 63/70 (90%), DISGUST 50/70 (71%),
SAD 44/70 (63%), FEAR 42/70 (60%), ANGRY 29/70 (41%),
NEUTRAL 18/60 (30%, weakest).
Per-actor accuracy: 1021 56.1%, 1022 61.0%, 1023 79.3%,
1024 40.2%, 1025 63.4%.

Actors 1021-1025 are now consumed for this configuration; next
frozen-config validation must use fresh actors.

CREMA-D attribution: Cao et al., CREMA-D, ODbL 1.0 / DbCL 1.0.
