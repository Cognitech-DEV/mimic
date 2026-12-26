# Colab notebooks

Colab is a compute backend, not the record: notebooks live here with
pinned versions, corpora are downloaded inside Colab from their
original sources, and only derived coefficients / aggregate metrics
come back (see `docs/research-direction.md`, Compute plan).

## gnm_teacher_smoke.ipynb — Phase 2 throughput smoke

Runs the official GNM Prediction stack (GLR `vit_large` + GMR
`vit_large` + Fitter `video_preset()` + OpenXR Mapper) on 20 CREMA-D
clips and reports per-stage wall-time so the full-corpus teacher run
(CREMA-D 7,442 / RAVDESS 480 clips) can be sized in hours and Colab
compute units before it is approved.

### Run it

1. Open the notebook in Colab under the account that carries the
   Google AI Pro / Colab Pro entitlement (the Cognitech Workspace
   account has none). Accept the Colab Terms of Service if prompted —
   only the account owner can do this.
2. Runtime → Change runtime type → **L4 GPU**. (Free-tier T4 is not
   the target; numbers must be for the runtime the full run would use.)
3. Run cells top to bottom. Expected sequence: install pinned
   `google/GNM@69a73d4` with the `[predict-all]` extra → download 20
   CREMA-D clips from the official GitHub LFS media endpoint →
   download/load checkpoints (~3.5 GB GLR+GMR, one-time, timed) →
   per-frame tracker/GLR/GMR timing → Fitter pipeline per clip →
   OpenXR timing → JSON summary.
4. **Watch the first Fitter clip.** It runs alone (includes JAX
   compile) and prints its wall-time. `video_preset()` is calibration
   2,000 steps on ≤100 keyframes + temporal 2,000 steps per 65-frame
   chunk, so per-clip cost may be minutes, not seconds. If clip 0
   already implies an unreasonable 20-clip total, stop — that number
   is the smoke result, and the full-run design (fewer steps, chunk
   sharing, identity-per-actor instead of per-clip) gets re-decided
   from it.
5. Download `smoke_summary.json` from the final cell and copy it back
   to the repo (results/), with the Colab runtime type and the CU
   balance before/after noted alongside.

### How to read the result

- `one_time_s`: install, data download, checkpoint download/load.
  Excluded from per-clip extrapolation; counts once per session.
- `per_frame_s_steady`: tracker / GLR / GMR / OpenXR seconds per
  frame, clip 0 excluded as warmup.
- `fitter_pipeline_per_clip_s.steady_median`: the number that sizes
  the full run. The pipeline re-runs tracker/GLR/GMR/PnP internally;
  `derived_fitter_only_median` subtracts the separately measured
  per-frame stages and is labelled derived, not measured.
- `extrapolation`: steady per-clip median × corpus clips, in runtime
  hours. CU is **not** computed from an assumed rate — multiply by
  the L4 CU/hour rate shown in the Colab Resources panel
  (`CU_RATE_PER_HOUR_L4` in the config cell). Calibration cost is
  fixed per clip and temporal cost is per 65-frame chunk, so the
  extrapolation assumes corpus clips resemble the smoke clips in
  length (mean frames reported in the JSON); RAVDESS needs its
  frames/clip checked before trusting its line.
- Shapes are asserted in-notebook (729 landmarks, identity 253,
  expression 383, OpenXR 68); a shape failure stops the run loudly
  rather than producing timings for a broken pipeline. The fitted
  parameters object structure is printed on clip 0 — coefficient
  extraction for the real teacher run is designed from that printout,
  not guessed here. No coefficient or identity values are written to
  the JSON summary.

### Data provenance

CREMA-D filenames are enumerated from the official
`processedResults/summaryTable.csv` (7,442 rows asserted) and sampled
deterministically across the sorted list; video files come from
`media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/`
(Git LFS media endpoint, single-file). Each download is verified as
real FLV (magic bytes + size), not an LFS pointer. Nothing is uploaded
from local corpus copies.
