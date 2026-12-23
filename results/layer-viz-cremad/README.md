# L1/L2 layer visualization on CREMA-D

Face-image figures for the layer catalog (docs/api-layers.md),
rendered on CREMA-D frames so they can be committed and shared —
the RAVDESS version (results/layer-viz/) stays local under its
CC BY-NC-SA license.

## Attribution

Source frames: CREMA-D (Crowd-sourced Emotional Multimodal Actors
Dataset, Cao et al.), actor 1001, sentence IEO, clips listed below.
CREMA-D is made available under the Open Database License (ODbL)
1.0 (http://opendatacommons.org/licenses/odbl/1.0/); rights in
individual contents are licensed under the Database Contents License
(DbCL) 1.0 (http://opendatacommons.org/licenses/dbcl/1.0/). These
figures are derived works shared under the same terms with this
attribution.

## Method

`harness/visualize_layers_cremad.py`, one peak frame per clip
(sampled every 6 frames, max summed MediaPipe blendshape
activation), center square crop resized to 448x448:

- L1: MediaPipe Face Landmarker 478 landmarks (iris highlighted),
  52 blendshapes (top 15); GNM GLR edge_xxs fp16 on the MediaPipe
  face ROI, 729 landmarks colored by anatomical region (GNM vertex
  groups), per-landmark uncertainty.
- L2: canonical landmarks (Procrustes-aligned to the same actor's
  neutral frame), Delaunay triangle strain vs neutral (face-region
  points), Voronoi cells by area, pseudo-depth iso-contours
  (MediaPipe z, not true depth), symmetry field (mirror distance).

Actor 1001 was already used in the cross-corpus diagnosis, so this
visualization consumes no fresh validation-v2 actors.

## Files

| File | Clip | Peak frame | Top blendshape |
|---|---|---|---|
| overview.png | all six, MP vs GLR overlay | — | — |
| neu_1001_IEO_NEU_XX.png | 1001_IEO_NEU_XX.flv | 42 | browDownLeft 0.62 |
| hap_1001_IEO_HAP_HI.png | 1001_IEO_HAP_HI.flv | 12 | mouthSmileRight 0.90 |
| sad_1001_IEO_SAD_HI.png | 1001_IEO_SAD_HI.flv | 42 | mouthSmileLeft 0.58 |
| ang_1001_IEO_ANG_HI.png | 1001_IEO_ANG_HI.flv | 6 | eyeSquintLeft 0.69 |
| fea_1001_IEO_FEA_HI.flv | 1001_IEO_FEA_HI.flv | 24 | jawOpen 0.55 |
| dis_1001_IEO_DIS_HI.png | 1001_IEO_DIS_HI.flv | 12 | browDownLeft 0.89 |

Per-frame scalar summaries in `stats.csv`.

## Observations

- Both landmark sets track the face well on CREMA-D's green-screen
  frontal framing; GLR additionally covers forehead/neck mesh.
- SAD peak frame's top blendshape is mouthSmileLeft — the acted
  sad expression at speech peak is not separable by single
  blendshapes, consistent with SAD being a weak class cross-corpus.
- Strain median |log area ratio| vs neutral: HAP 0.37, DIS 0.31,
  FEA 0.25, ANG 0.13, SAD 0.11 — magnitude ordering matches
  perceived expressiveness, but single-frame strain remains noisy
  (see results/layer-viz/).
