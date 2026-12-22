# System-level evaluation (development compass)

End-to-end streaming simulation of the app pipeline on local RAVDESS
time series (8 actors, 480 clips, LOAO): decisions every 0.25 s,
face 3 s / audio 4 s windows, late fusion 0.7/0.3. Script:
`harness/system_eval.py`. Aggregate metrics only.

Compass metrics — every system change should move at least one
without regressing others:

- Cold-start curve: accuracy vs time from start
  (0.5 s: 30.0% -> 2 s: 59.0% -> 3.5 s: 71.6%). Early seconds are
  weak because windows are unfilled and classifiers were trained on
  full windows; training on partial windows is the known fix.
- Final fused accuracy ~68.8% (window sweep), per-class recall:
  DISGUST/HAPPY strongest, FEAR weakest (28/64).
- Modality dropout: face-only 70.5% at final tick (long clips),
  audio-only 40.0% — face carries, voice rescues FEAR/SAD.
- Latency budget: decision latency = window length (3-4 s to full
  accuracy); compute per decision is negligible with incremental
  rolling statistics; feature extraction dominates (face 28.5 ms/
  frame CPU measured, audio ~44 ms/clip).
- Backend precision: GLR fp16 deviation 0.03 px (usable), int8
  1.26 px (not yet) — see ../glr-precision/.
