# E1 engineering group: ROI-aligned crop vs center crop (2026-12-23)

Protocol: RAVDESS 480 clips / 8 actors, same 3 frames/clip
(n//4, n//2, 3n//4) as center-crop baseline. MediaPipe Face
Landmarker bbox +20% expansion, square crop -> 448 -> GLR fp16 ->
solver. GB cal (in-fold feature selection, leave-self-out neutral
calibration), audio log-linear fusion weight sweep. Center baseline
reproduced in the same run: face 64.4%, fusion w0.4 75.4%.

## Result: ROI crop hurts

| config | face | fusion w0.4 | w0.5 | w0.6 | reproj px | ms/frame |
|---|---|---|---|---|---|---|
| center crop | 64.4% | 75.4% | 75.0% | 72.5% | 10.7 | ~322 |
| ROI crop +20% | 58.8% | 70.2% | 70.2% | 68.8% | 16.4 | ~347 |

Per-class fusion w0.4 (ROI): ANGRY 48/64, DISGUST 57/64, FEAR
32/64, HAPPY 54/64, NEUTRAL 79/96, SAD 32/64, SURPRISE 35/64.
MediaPipe misses: 0/1440 frames. ROI side = 0.669 of frame min
side, so the face is enlarged ~1.49x; reproj normalized by that
factor is ~11.0 px, comparable to center crop — the solver is not
the failure point. Timing (host, throttled): MediaPipe 25.5 ms,
GLR 91.7 ms, solve 44.3 ms per frame on uncached frames.

Interpretation: GLR was trained with its own ROI convention
(metadata roi expansion 0.2 around a detector box that includes
head context). A tight landmark-bbox crop shifts the input
distribution (forehead/chin context cut, scale changed), so
landmarks degrade despite higher effective resolution. ROI
alignment is not free accuracy; it must match the model's
training crop convention. Follow-up cell: detector-box crop with
GLR's documented expansion, or scale-only normalization.

## Joint Pareto review (T2 academic + E1 engineering pair)

- Blendshape full-window (T2): fusion 75.4% at 28.5 ms/frame.
- GNM center-crop 3 frames: fusion 75.4% at ~322 ms/frame.
- GNM ROI-crop (E1): fusion 70.2% at ~347 ms/frame — dominated.
- Verdict: on current evidence the cheap blendshape path is
  Pareto-optimal; GNM's case rests on full-window temporal
  features (not yet run, extraction-expensive) and solver v2
  identity, not on crop engineering. E1 as implemented is
  rejected; the crop-convention variant is a new cell, not a fix
  assumed to work.
- Next pair suggestion: academic = GNM full-window temporal
  (same-condition vs T2) or L2 head-pose/gaze features;
  engineering = keyframe selection (E2, speed) + solver warm
  start/reduced basis (E3). Decide after pair, per rule.
