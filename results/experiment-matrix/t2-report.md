# Mimic T2 temporal features — 2026-12-23 (academic group)

Protocol: RAVDESS 8 actors / 480 clips, LOAO, CALM counted as NEUTRAL.
MediaPipe blendshape sequences (cached timeseries, ~15 fps) — this is
T2a: temporal dynamics tested cheaply on blendshapes before paying
GLR sequence extraction. Calibration = per-actor neutral-mean
subtraction on level features, leave-self-out for neutral clips
(enrollment assumption, same as GB cal). Fusion mandatory:
face-only / audio-only (51.9%) / log-linear fused, w swept 0.3-0.6.

## Results (calibrated rows; full table in results.json)
| config | dim | face | fused (best w) | pred ms/clip | model |
|---|---|---|---|---|---|
| A mean+peak GB | 104 | 67.9% | **75.4%** (w0.4) | 0.67 | 1.45 MB |
| B full dynamics GB | 468 | **69.4%** | 74.6% (w0.5) | 1.17 | 2.14 MB |
| C phase-thirds GB | 312 | 67.5% | 73.8% (w0.5) | 0.71 | 1.83 MB |
| A mean+peak logreg | 104 | 62.7% | 72.7% (w0.5) | 0.012 | 9.7 KB |
| C phase logreg | 312 | 66.0% | 74.2% (w0.5) | 0.015 | 26 KB |
| B full dynamics logreg | 468 | 62.7% | 70.8% (w0.5) | 0.029 | 39 KB |
| D dynamics-only logreg | 364 | 48.5% | 63.5% (w0.5) | 0.022 | 31 KB |

Uncalibrated rows all collapse to 48-54% face / 61-63% fused:
calibration, not classifier or dynamics, is the dominant factor
on the blendshape path (opposite sign to GNM logreg earlier).

## Findings
1. **Temporal dynamics help face-only, not fused (yet).** B adds
   std/range/velocity/slope/IQR/time-to-peak: face 67.9 -> 69.4%
   (+1.5 pt, best face-only so far) but fused 75.4 -> 74.6%.
   Phase-thirds help logreg (+3.3 face, +1.5 fused vs A logreg).
   Dynamics-only is weak (48.5%): dynamics are a supplement,
   not a representation.
2. **Blendshape full-window ties the GNM best at ~1/11 extraction
   cost.** A GB cal fused 75.4% = GNM GB cal 75.4%, face 67.9 vs
   64.4%, extraction 28.5 ms/frame vs GLR+solver ~322 ms/frame
   (host CPU). Caveat: not apples-to-apples — blendshape used the
   full sequence mean+peak, GNM used 3 frames/clip. The honest
   reading: GNM's advantage is unproven until it also gets
   full-window treatment; on current evidence the cheap path is
   Pareto-dominant for the emotion app.
3. **Cross-corpus (frozen A config, face-only, 6 classes):**
   logreg RAVDESS LOAO 67.3% -> CREMA-D 55.6% (807 clips,
   gap -11.7 pt); GB 72.8% -> 55.5% (gap -17.3 pt). Both far
   above the previous cross-corpus 44.7%. GB's dev advantage
   does not transfer; logreg is the cross-corpus-equal,
   150x smaller model. CREMA-D has no audio probs yet, so the
   fused number remains unvalidated cross-corpus.
4. Gap to 80% unchanged at 4.6 pt on dev; cross-corpus fused
   gap is the real unknown.

## Verdict / next
- T2a done; T2 on GLR expression sequences still pending and now
  must beat 75.4% fused / 69.4% face to justify its cost.
- Alternating rule: next group is engineering E1 ROI-aligned crop
  (accuracy source for GLR path), unless Kiji redirects to GLR
  temporal extraction or CREMA-D audio for fused validation.
- Not yet archived to repo results/experiment-matrix.
