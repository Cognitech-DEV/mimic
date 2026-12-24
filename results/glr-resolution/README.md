# GLR input resolution + ROI crop (2026-12-24, phase-2 pair 1 engineering)

Question: Fold8 fp16 GLR runs ~9-10 fps against the >=10 fps gate.
Can a smaller GLR input (384/320/256 vs 448) buy speed at acceptable
landmark/solver deviation, keeping the canonical ROI crop? And is
the canonical ROI crop (GLR metadata `roi_info`: detector box,
expansion 0.2, constant padding) better than the harness center crop?

Method (`harness/glr_resolution.py`, pop-os): 40 RAVDESS mid-frames
evenly spaced over the sorted clip list (all actors/emotions;
evaluation only, aggregate metrics; CREMA-D untouched). Detector =
BlazeFace bundled in `face_landmarker.task` (mean box side 377 px,
ROI x1.2 side 452 px on 1280x720 frames). Reference = canonical ROI
x1.2 at 448; deviations in 448-ROI px, crop configs mapped through
original-image coordinates. Solver = GlrExpressionSolver reprojection
and expression-coefficient deviation vs reference. Latency = host
CPU fp16 XNNPACK 4 threads, interleaved rounds, ratios only.

## Findings

1. **The shipped graph cannot take a smaller input.** Plain
   `resize_tensor_input` to 384/320/256 fails under both XNNPACK and
   builtin kernels: a learned separable pooling tokenizer maps the
   28x28 stem output to 10x10 tokens via fixed reshape constants
   ([28,7168], [10,28,256]) and [28,10] pooling matrices.
2. **Flatbuffer surgery runs but is unusable.** Editing the reshape
   constants and interpolating the pooling matrices to [N/16,10]
   (linear, x28/S sum compensation; scale/alignment variants probed,
   none materially better) gives real latency ratios
   0.83 / 0.68 / 0.58 at 384/320/256 (1.20x / 1.46x / 1.73x), close
   to the analytic FLOPs estimate 0.82 / 0.66 / 0.54 (spatial stem
   is 68.9% of MACs, token transformer + head fixed; glr_flops.csv).
   But landmark deviation vs 448 is mean 5.4 / 10.3 / 44.3 px
   (median 4.6 / 10.4 / 40.9), coefficient RMS deviation 44% / 41% /
   145% of reference magnitude, cosine 0.84 / 0.87 / 0.91. All far
   beyond the int8 anchor (1.26 px mean, already rejected). Solver
   reprojection barely moves (13.4-13.7 vs 15.0 orig px) — the
   similarity fit absorbs the shift, so reprojection alone would
   have hidden the damage.
3. **The pixels are not the blocker; the tokenizer is.** Down-up
   proxy (ROI downsampled to N, upsampled to 448 — information-loss
   bound for a native-N model): deviation mean 0.88 / 1.11 / 1.43 px,
   median 0.48 / 0.59 / 0.74, coefficient RMS deviation 2.6% / 3.3% /
   4.2%, cosine >= 0.9992, reprojection +0.5-1.2%. A native or
   fine-tuned 320 model would plausibly keep solver output nearly
   intact while gaining ~1.46x GLR speed (relative; if GLR-bound,
   9-10 fps -> ~13-15). That requires retraining/tokenizer
   adaptation or an official smaller GLR — not obtainable by resize
   or naive surgery. 256 information loss is already at/above the
   int8 deviation level; 320 is the target if this route opens.
4. **Canonical ROI shows no advantage over center crop here.**
   Center vs ROI x1.2: landmark deviation median 1.63, mean 3.36,
   p95 13.6 ROI-px; coefficient RMS deviation 17%, cosine 0.987.
   Normalized to original-image px, model self-consistency slightly
   favours center: solver reprojection 14.2 (center) vs 15.0
   (ROI x1.2) vs 14.8 (ROI x1.4, the 0.2-per-side reading);
   variance 15.4 vs 17.8 vs 16.5 px^2. Deviation is not accuracy
   (no landmark ground truth) and the GLR training detector may
   differ from BlazeFace, so this does not prove center crop is
   more accurate — but there is no evidence here to switch crops,
   consistent with E1's rejection of the (different, landmark-bbox)
   ROI crop. An emotion-accuracy A/B of detector-box ROI remains
   untested; the app currently squashes the whole frame, which is
   neither crop.

## Verdict

No deployable lower-resolution GLR today: 384 surgery buys only
1.20x at 5.4 px mean deviation. Keep 448. Speed must come from
delegates/scheduling (hetero-sim) or a future native-320 model
(tokenizer fine-tune), where the proxy bound says deviation would
be acceptable and the gain ~1.46x. Keep center crop in the harness;
do not adopt canonical ROI on this evidence.

Caveats: 40 frames, one frame per clip; host latency ratios, not
phone fps; expansion-factor reading assumed (x1.2 primary, x1.4
sensitivity — conclusion unchanged); proxy uses INTER_AREA/INTER_LINEAR
resampling, a native model could differ either way.
