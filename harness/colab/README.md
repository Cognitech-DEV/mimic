# Colab notebooks

Colab is a compute backend, not the record: notebooks live here with
pinned versions, corpora are downloaded inside Colab from their
original sources, and only derived coefficients / aggregate metrics
come back (see `docs/research-direction.md`, Compute plan).

## gnm_teacher_smoke.ipynb — Phase 2 throughput smoke

Runs the official GNM Prediction stack (GLR `vit_large` dense
landmarks + GMR `vit_large` + Fitter `video_preset()` + OpenXR
Mapper; detector/tracker `edge_xxs` per the official demo notebook's
Balanced profile, LiteRT `accelerator="gpu"`) on 20 CREMA-D
clips and reports per-stage wall-time so the full-corpus teacher run
(CREMA-D 7,442 / RAVDESS 480 clips) can be sized in hours and Colab
compute units before it is approved.

### Run it

1. Open the notebook in Colab under the account that carries the
   Google AI Pro / Colab Pro entitlement (the Cognitech Workspace
   account has none). Accept the Colab Terms of Service if prompted —
   only the account owner can do this.
2. Runtime → Change runtime type → **A100 GPU** (80 GB, 13.1
   CU/hour per the Resources panel on 2026-12-27; L4 was unavailable
   that day and the T4 fallback is not the target — numbers must be
   for the runtime the full run would use). Connect only when ready
   to run immediately: an idle connected runtime drains CU
   (T4 fallback idled overnight 2026-12-26/27 and burned ~9.7 CU).
3. Run cells top to bottom. Expected sequence: install pinned
   `google/GNM@69a73d4` with the `[predict-all]` extra → download 20
   CREMA-D clips from the official GitHub LFS media endpoint →
   download/load checkpoints (~3.5 GB GLR+GMR, one-time, timed) →
   1-frame GPU probe (detector/GLR/GMR; backend failures surface here,
   no silent CPU fallback) → per-frame clip 0 alone as a gate, then
   19 clips (heartbeat prints elapsed + GPU util every 15 s, 180 s
   per-clip timeout guard) → Fitter clip 0, then the rest (900 s
   guard) → OpenXR timing → JSON summary.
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
  hours, and CU at `CU_RATE_PER_HOUR` in the config cell (A100
  13.1 CU/hour as shown in the Colab UI on 2026-12-27 — edit if the
  runtime differs; the rate is read from the UI, never assumed).
  Calibration cost is fixed per clip and temporal cost is per 65-frame chunk, so the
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

### Run log

- **2026-12-27 08:52–08:56 JST, A100 80 GB (13.1 CU/hour)** —
  first attempt, failed at model load. Install cell succeeded
  (`install_s=60.7`, pinned `69a73d4`, `[predict-all]`), data cell
  downloaded the 20 clips (`data_s=21.4`), then
  `from gnm.prediction import gnm_loader` raised
  `ModuleNotFoundError: No module named 'gnm'`. Root cause: pip
  editable install registers a `.pth`/finder hook that only a fresh
  interpreter processes; the already-running Colab kernel never sees
  it (`importlib.invalidate_caches()` does not help — reproduced
  locally in a venv against the pinned commit). `gnm/` is a
  namespace package at the clone root, so the install cell now
  inserts the clone root into `sys.path`, verifies `import gnm` +
  `gnm_loader` loudly in the same cell, and prints the pip output
  tail with an explicit return-code assert. Runtime disconnected
  after the failure; CU 190.32 → 190.21.
- **2026-12-27, A100 80 GB (13.1 CU/hour)** — second attempt,
  import fix verified (`install_s=51.8`, `data_s=17.5`, model load
  43 s: GLR 12.31 / GMR 16.96 / head 1.21 / OpenXR 0), then the
  per-frame cell hung 1,063 s with zero output inside clip 0
  `tracker.track_in_video` (stack: `landmark_tracker.py:120` →
  `landmarks.predict_from_rois` → chunked batches →
  `backends/tflite.py` `compiled_model.run_by_name`); interrupted,
  GPU RAM 59.9/80 GB, CU 189.43 → 184.11, runtime disconnected.
  Root cause, from source @ `69a73d4`: the notebook had copied the
  workstation examples (`fit_gnm_to_video.py`), which build detector
  **and** tracker from the `vit_large` landmark model and pass no
  accelerator — and `BackendOptions.accelerator` defaults to CPU
  (`predictors/backends/base.py:71`), `num_threads` unset. So a
  1.6 GB ViT-Large ran on CPU for: sliding-window detection
  (~200 ROIs at ratios 0.75/1.0/1.25, overlap 0.8, chunk 32) plus
  tracker `refinement_steps=2` (3 single-ROI forwards/frame). The
  GPU sat idle except JAX preallocation (demo sets
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`; we didn't). The official
  Colab demo (`gnm/prediction/demos/gnm_prediction_demo.ipynb`)
  instead uses its Balanced profile — dense landmarks `vit_large`,
  detector **and tracker** `edge_xxs`, GMR `vit_large` — with
  `TFLiteOptions(accelerator="gpu"|"cpu", num_threads=min(cpu,16))`.
  Fix applied: Balanced profile + `accelerator="gpu"` for all three
  models, XLA preallocate off, 1-frame GPU probe before clip loops
  (GPU dynamic-dim / incomplete-delegation failures raise loudly at
  load/probe, `backends/tflite.py:193-255`), clip 0 alone as gate,
  heartbeat + per-clip timeout guards. Semantic cost: box/ROI
  trajectory now comes from `edge_xxs` (official Balanced); dense
  landmarks, GMR init and Fitter remain `vit_large`, so teacher
  quality changes only via ROI placement. Next run expectation:
  per-frame stages should drop from >11 s/frame (CPU lower bound)
  to sub-second/frame if LiteRT GPU delegation works on A100 —
  the probe cell verifies this in seconds before any clip loop
  burns CU; Fitter per-clip cost remains the open number.

### Data provenance

CREMA-D filenames are enumerated from the official
`processedResults/summaryTable.csv` (7,442 rows asserted) and sampled
deterministically across the sorted list; video files come from
`media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/`
(Git LFS media endpoint, single-file). Each download is verified as
real FLV (magic bytes + size), not an LFS pointer. Nothing is uploaded
from local corpus copies.
- **2026-12-27, A100 40 GB** — third attempt (Balanced profile +
  `accelerator="gpu"`): install 61.7 s, data 28.3 s, then load-models
  cell raised `RuntimeError` loading GLR `vit_large` on GPU (LiteRT
  `CompiledModel.from_buffer`, message truncated by Colab output);
  probe not reached, CU 184.11 → 183.99, runtime disconnected.
  Diagnosis from source @ `69a73d4`: `TFLiteOptions` has **no**
  `enforce_full_delegation` field — only `accelerator` /
  `num_threads` / `enforce_f32=True` (`backends/tflite.py:35-58`).
  Full delegation is hard-coded: a GPU-only request whose graph is
  not fully non-CPU accelerated raises `RuntimeError: ... not fully
  accelerated ... Refusing to fall back to CPU`
  (`tflite.py:189-215`), and partial GPU+CPU delegation is
  unreachable through the public API (`accelerator` is a single
  cpu/gpu enum, `backends/base.py`, mapped GPU-only). The official
  demo's default is in fact `accelerator="cpu"` with
  `num_threads=min(cpu,16)` (Balanced profile; GPU is an opt-in
  param), and `ai-edge-litert` is unpinned in `pyproject.toml`.
  Whether the raise was the full-delegation check or delegate
  creation inside `from_buffer` is unproven — the message was
  truncated; the load cell now prints full tracebacks and the
  installed litert version. Fix: per-model pre-registered fallback
  chain GPU → CPU(16 threads), each attempt timed with full
  traceback on failure, `accelerator_used` + attempts recorded in
  the summary JSON (`model_load`, `any_cpu_fallback`), guards
  widened on CPU fallback, and a probe-extrapolated cost gate
  (`MAX_EST_PER_CLIP_S=600`) before clip loops. Semantics: CPU
  fallback runs identical weights/precision, so teacher quality is
  unchanged — only cost. Rejected alternatives: partial delegation
  (not exposed by the API), dense landmarks on `edge_xxs` (729-pt
  quality downgrade into the Fitter), frame subsampling (changes
  temporal semantics). CPU cost expectation: the earlier all-CPU
  hang implies ≳4 s per `vit_large` forward unbatched/unthreaded;
  batched + 16 threads should land ~1–4 s/frame for dense GLR
  (demo quotes ~45 s/12-frame scenario on a 24-core workstation),
  i.e. minutes per clip if GLR/GMR fall back — the probe measures
  this in seconds and the gate stops an unreasonable run.
- **2026-12-27, A100 40 GB (9.59 CU/h)** — fourth attempt (fallback
  chain): the chain worked — `glr_vit_large` GPU full-delegation
  failed and fell back to CPU (`ANY_CPU_FALLBACK=True`, litert
  2.5.0), `detector_edge_xxs` loaded OK — but the load cell then
  crashed with `KeyError: 'detector'`: the summary loop looked up
  `MODEL_LOAD['detector']` while registration used
  `'detector_edge_xxs'`. Guards/probe never reached; CU
  183.2 → 182.85, runtime disconnected. Note the A100 variant
  matters for cost: 40 GB allocation bills **9.59 CU/h** vs
  **13.1 CU/h** for the 80 GB variant seen earlier — check which
  variant Colab allocated before extrapolating CU. Confirmed:
  `glr_vit_large=cpu`. Unread (output truncated): GMR and detector
  `accelerator_used`. Fix: summary-loop key aligned to
  `detector_edge_xxs`; accelerator summary now prints one model per
  line (load cell and final summary) so truncation cannot hide a
  model's accelerator; `check_notebook.py` statically verifies
  every literal `MODEL_LOAD` lookup is a registered `load_model`
  name, compiles all cells, and mock-runs the summary loop — run it
  before every Colab upload.
- **2026-12-27, A100 80 GB, all-CPU fallback — final smoke result.**
  Personal profile; CU 182.06 → 172.42 (9.64 CU). Despite the
  A100-80GB allocation, **every model fell back to CPU**:
  `glr_vit_large` / `gmr_vit_large` / `detector_edge_xxs` all
  `accelerator_used=cpu`, `any_cpu_fallback=true`, litert 2.5.0,
  12 CPU threads. Probe estimate ~200 s/clip (gate passed).
  Per-frame stage (tracker+GLR+GMR): clip0 331.0 s / 68 frames
  (tracker 7.81 / GLR 286.34 / GMR 36.62), clip1 499.6 s / 103 f,
  clip2 379.1 s / 78 f, clip3 451.6 s / 93 f. Steady per-frame:
  tracker 0.102, GLR `vit_large` **4.218**, GMR 0.536, total
  **4.855 s/frame** — dense GLR on CPU is 87% of per-frame cost.
  Fitter pipeline clip0 434.1 s (includes JAX compile; derived
  fitter-only ≈ 434.1 − 331.0 = 103.1 s). OpenXR 0.16 ms/frame
  (negligible). Mean 85.5 frames/clip over the 4 measured clips.

  **Cost extrapolation (corrected formula).** The notebook summary
  printed `cremad runtime_hours=8.97` — wrong: it extrapolated only
  the fitter-pipeline median, and on partial data
  `derived_fitter_only` went negative (pipeline/per-clip misalignment
  artifact). Fixed: `per_clip_s = steady_s_per_frame ×
  mean_frames_per_clip + derived_fitter_only_s_per_clip`
  (fitter term is derived-only because the pipeline re-runs
  tracker/GLR/GMR; adding full pipeline time double-counts), with
  non-positive derived values reported as None and never
  extrapolated. Verified on the measured numbers:
  4.856 s/f × 85.5 f + 103.1 s = **518.3 s/clip** →
  CREMA-D 7,442 clips ≈ **1,071 h ≈ 14,036 CU @13.1 CU/h**
  (10,275 CU @9.59 for the 40 GB variant); RAVDESS 480 clips
  (same frames/clip assumed) ≈ 69.1 h ≈ 905 CU. Against a
  remaining balance of ~172 CU, full-corpus official-stack
  extraction on CPU fallback is infeasible by two orders of
  magnitude. Conclusion recorded in `results/DECISIONS.md`
  (Phase 2 cost gate): no full run until Phase 2 is re-decided
  (frame subsampling/keyframes, GMR-only arm, GLR `edge_xxs`,
  GPU-delegation fix, or subset corpus).
