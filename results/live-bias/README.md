# Live bias: FEAR/SAD monopoly, NEUTRAL ~0 — root cause + fix (2026-12-24)

Trigger: Fold8 live log (MediaPipe 29–30 fps, GNM GLR CPU 7.8 fps):
emotion predictions monopolized by FEAR/SAD, NEUTRAL ~0, SURPRISE
constantly 0. Shipped config: phase-2 main (CREMA-D 80-actor train,
GNM fused val 76.1 / blendshape 74.3, `phase2_models.bin` v1,
Calibrate enrollment).

SURPRISE first: by design. CREMA-D has 6 labels (no SURPRISE);
`Phase2Models.estimate` hard-codes SURPRISE = 0 and the UI rendered
it as a 0.00 bar. Fix: UI shows "n/a — not in 6-class model".

## Reproduction (harness, val actors 1081–1091, 902 clips)

`harness/live_bias_eval.py` retrains the shipped config exactly
(baseline reproduces GNM face 67.4 / BS 68.3 / audio 51.1 / fused
76.1 / 74.3) and perturbs one live-protocol factor at a time.
Diagnostic only; fix choices were made on dev actors 1065–1080
(`harness/live_bias_train.py`).

| factor | result |
|---|---|
| clip protocol, enrolled (reported) | fused GNM 76.1, NEUTRAL recall 86.4 |
| population-default calibration, clip features | fused 56.0 both paths; NEUTRAL predicted 4.3% of clips, recall 17.4 (GNM) / 9.8 (BS); BS face NEUTRAL pred 1.9%, DISGUST 39.0 |
| app audio estimator (exact port) + population cal | audio acc 18.8, FEAR = 94.2% of predictions |
| app audio, blind trailing 4 s (silence-padded) + population | FEAR = 99.2% of predictions |
| combined live, unenrolled | fused acc 18.8 (GNM) / 21.0 (BS); FEAR 98.2 / 96.1% of predictions, NEUTRAL 0.0 — matches the Fold8 log |
| app audio + 1 s-subwindow enrollment (app Calibrate v1) | audio acc 18.6 (pad-4 s), FEAR 79.4%; fused SAD recall 0.0 |
| silence audio (no speech), ungated fusion | audio probs DISGUST ≈ 0.99; neutral face fused → DISGUST 73–100%, NEUTRAL 0 |
| GNM window/fps (enrolled) | stride-2 (~7.5 fps) face 66.0 (−1.4 pt); trailing 1.5 s 61.8; \|peak\| mean ratio 0.86 at 1.5 s |
| GNM 1 s-subwindow enrollment | face 67.0 — enrollment subwindow length is not the face problem |

Audio feature shift (app estimator vs librosa clip, in train global
std): MFCC1 mean −4.14σ (93.4 → 27.7; librosa power-to-dB MFCC vs app
ln-energy DCT), MFCC stds −1.6…−2.2σ, voiced-ratio −4.12σ (harness
voiced = RMS > p40, ratio ≈ 0.598 near-constant; live VAD ratio
varies), duration 4.0 s constant live vs 2.45 s trimmed clip,
log-RMS range 9.8 vs 2.0 when silence pads the window. The audio
logreg was scoring inputs several σ outside its training
distribution on its highest-weight features.

Root causes, in contribution order:

1. **Audio estimator + window mismatch** (dominant): model trained
   on librosa whole-trimmed-clip features; app fed a streaming
   estimator over a blind trailing 4 s window including silence,
   with no speech gate — silence itself scored ≈0.99 DISGUST and
   fused at weight 0.5. Violates the standing design rule
   "audio VAD-aligned, never blind trailing" (AGENTS.md).
2. **Calibration-state mismatch**: one model per modality trained
   under per-actor neutral enrollment; unenrolled live use fed
   population-default calibration into it. NEUTRAL collapses first
   (individual neutral offset reads as emotion).
3. **Enrollment protocol mismatch (audio)**: Calibrate built audio
   neutral stats from 1 s subwindows; live features spanned 4 s —
   duration/voiced-ratio baselines never matched live values.
4. **GLR squash preprocessing** (GNM path): app resized the whole
   portrait frame to 448×448; harness center-crops a square.
   Simulated on val clips (landscape squash): coefficient RMS
   2.19× harness, face acc 60.0 vs 67.4, ANGRY 34% of predictions,
   NEUTRAL 8.2%. Direction differs on a portrait phone; magnitude
   is the evidence.
5. Not factors: MediaPipe 30 fps peak (peak mean +3.5%, face acc
   68.9 vs harness-rate 68.3 — no thinning shipped), GNM warm-start
   solver (coefficients identical, acc unchanged), GNM enrollment
   subwindow length (above). Blendshape trailing 1.5 s: 63.2 —
   window length matters, 3 s kept.

## Fix (asset v2 + app protocol)

- **Dual-calibration models**: per modality (GNM HGB, blendshape
  HGB, audio logreg) ship enrolled-calibration and
  population-calibration models; app selects by that modality's
  enrollment state. Unenrolled input is in-distribution for the
  model scoring it.
- **Audio model retrained on the app estimator**: exact Python port
  (`harness/app_audio_features.py`) over the live segment protocol —
  trailing 2.5 s span ending at the last voiced frame. CREMA-D only.
- **Speech gate**: no audio estimate unless last voiced ≤ 1.2 s ago,
  ≥ 20 voiced frames in segment, voiced ratio ≥ 0.2; otherwise
  face-only fusion. UI labels modality + baseline state.
- **Enrollment aligned**: audio neutral stats from 2.5 s
  speech-filtered chunks; old `calibration.bin` (MIMC) rejected,
  re-enrollment required. Face enrollment unchanged (1 s
  subwindows, thinned to ~15 fps).
- **GLR center square crop** before 448×448 resize (was whole-frame
  squash; harness protocol is center crop), landmarks mapped back
  to full-frame coordinates.

Dev choice (actors 1065–1080, train 1001–1064, 1,311 clips):
enrolled fused GNM 78.9 / BS 78.4, population fused 65.1 / 66.4
(dual models) vs mixed-calibration single model 77.6 / 64.1 and
v1-model-on-population-input 56.1 / 62.4. App-estimator segment
audio (enrolled) dev 55.5.

## Fixed-protocol validation (val 1081–1091, export report)

| state | path | face | audio | fused | NEUTRAL recall (fused) |
|---|---|---|---|---|---|
| enrolled | GNM | 67.4 | 50.9 | 75.1 | 87.9 |
| enrolled | blendshape | 68.3 | 50.9 | 73.4 | — |
| population | GNM | 55.1 | 47.3 | 63.1 | 68.2 |
| population | blendshape | 57.6 | 47.3 | 66.3 | — |

Enrolled fused is −1.0 pt vs the librosa-audio 76.1 (app-estimator
audio 50.9 vs librosa 51.1): the price of training on the estimator
the app actually runs. Unenrolled live goes from fused 18.8/21.0
(FEAR 96–98% of predictions, NEUTRAL 0) to 63.1/66.3 with NEUTRAL
predicted 22.1% (GNM). Export traversal vs sklearn max prob diff
0.0 for all six models. Asset 1,603,013 B (v1: 801,885 B).
Audio-enrollment proxy (neutral stats from 4 segment rows):
fused GNM dev 78.3 / val 74.5 vs 78.9 / 75.1 with full neutral
sets — 10 s enrollment is sufficient in simulation.

## Not verified

- Live accuracy on device / spontaneous speech: still unmeasured.
  All numbers are acted-corpus protocol simulations; camera framing,
  mic gain/AGC, MediaPipe LIVE_STREAM smoothing vs harness IMAGE
  mode, and spontaneous-vs-acted domain shift remain.
- Enrollment with continuous speech (4 audio chunks) vs CREMA-D
  neutral clips: proxy only (above).
- Population-baseline accuracy is materially below enrolled
  (~65 vs ~79 dev fused): enrollment remains the recommended path;
  UI now says so instead of silently degrading.

Files: `results.csv`, `live_bias.png`; scripts
`harness/live_bias_eval.py`, `harness/live_bias_train.py`,
`harness/live_bias_face_seq.py`, `harness/app_audio_features.py`,
export `harness/export_phase2_models.py` (v2).
