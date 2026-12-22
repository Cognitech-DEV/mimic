# L1/L2 layer visualization

`harness/visualize_layers.py` renders one expressive frame plus a
same-actor neutral frame as a 3x3 panel grid so the layer catalog
(docs/api-layers.md) can be inspected visually:

- L1: MediaPipe 478 landmarks (iris highlighted), GNM GLR 729
  landmarks colored by anatomical region (vertex groups from the GNM
  head model), top-15 blendshapes, GLR per-landmark uncertainty.
- L2: canonical landmarks (Procrustes to neutral), Delaunay triangle
  strain vs neutral (face-region points only), Voronoi cells by area,
  pseudo-depth iso-contours (MediaPipe z, not true depth), symmetry
  field (mirror-overlay distance).

The output image is derived from RAVDESS frames (CC BY-NC-SA, local
evaluation only) and is therefore **not committed**; it is written to
the gitignored fixtures folder or a caller-chosen path. Only the
script and this description enter the repository.

First run findings (happy frame, actor 01, GLR fp16 on MediaPipe ROI):

- GLR coverage extends over the full head/neck mesh, not just the
  face oval; region coloring makes tongue/teeth/iris-ring points
  directly identifiable.
- GLR uncertainty is lowest on lips/eyes and highest on neck/ears,
  as expected for occluded or out-of-ROI geometry.
- Single-frame Delaunay strain is noisy: median |log area ratio|
  ~0.32 vs neutral even after Procrustes alignment and face-region
  restriction. Triangle-level strain needs temporal smoothing or
  region aggregation before it is a usable feature; this is a
  measurement result, not a plotting artifact.
- Symmetry-field median mirror distance ~0.007 (normalized units),
  p95 ~0.025, concentrated at the face boundary.
