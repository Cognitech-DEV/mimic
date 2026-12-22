"""Visualize L1 measurements and L2 derived signals on one face frame.

Purpose: make the layer catalog (docs/api-layers.md) tangible. One
expressive frame plus a same-actor neutral frame produce a panel grid:

  L1  MediaPipe 478 landmarks (iris highlighted)
      GNM GLR 729 landmarks colored by anatomical region
      MediaPipe 52 blendshapes (top channels)
      GLR per-landmark uncertainty
  L2  Canonical landmarks (Procrustes-aligned to neutral)
      Delaunay triangle strain (area change vs neutral)
      Voronoi cells colored by cell area
      Pseudo-depth iso-contours (MediaPipe z; not true depth)
      Symmetry field (mirror-overlay distance)

Licensing: input frames come from RAVDESS (CC BY-NC-SA, local
evaluation only). The output image is derived data: it stays in the
gitignored fixtures/ folder and must never be committed or shipped.
Only this script and aggregate descriptions enter the repository.

Run from harness/ with local assets present, e.g.:
  python visualize_layers.py \
    --neutral data/clips/01-01-01-01-01-01-01.mp4 \
    --expressive data/clips/01-01-03-02-01-01-01.mp4 \
    --landmarker data/face_landmarker.task \
    --glr-model data/glr/model_fp16.tflite \
    --glr-metadata data/glr/metadata.json \
    --gnm-npz data/glr/gnm_head.npz \
    --out fixtures/layer_viz.png
"""
import argparse
import json
import pathlib

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from scipy.interpolate import griddata
from scipy.spatial import Delaunay, Voronoi

EMOTION_NAMES = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


def read_frame(clip: pathlib.Path, frame_index: int = 45) -> np.ndarray:
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {frame_index} from {clip}")
    h, w = frame.shape[:2]
    side = min(h, w)
    crop = frame[(h - side) // 2:(h - side) // 2 + side,
                 (w - side) // 2:(w - side) // 2 + side]
    return cv2.cvtColor(cv2.resize(crop, (448, 448)), cv2.COLOR_BGR2RGB)


def mediapipe(rgb: np.ndarray, model: pathlib.Path):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        output_face_blendshapes=True,
        num_faces=1,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        raise SystemExit("MediaPipe found no face")
    points = np.array([[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]])
    blendshapes = {}
    if result.face_blendshapes:
        blendshapes = {c.category_name: c.score
                       for c in result.face_blendshapes[0]}
    return points, blendshapes


def glr(rgb: np.ndarray, model: pathlib.Path):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(model), num_threads=4)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]["index"]
    outs = [d["index"] for d in interpreter.get_output_details()]
    interpreter.set_tensor(inp, rgb[None])
    interpreter.invoke()
    landmarks = interpreter.get_tensor(outs[0])[0] / 448.0
    variances = interpreter.get_tensor(outs[1])[0][:, 0]
    return landmarks, variances


def glr_on_roi(rgb: np.ndarray, mp_points: np.ndarray, model: pathlib.Path):
    """Run GLR on the MediaPipe face ROI (its expected input), map back
    to full-frame normalized coordinates."""
    lo = mp_points[:, :2].min(0)
    hi = mp_points[:, :2].max(0)
    center, size = (lo + hi) / 2, (hi - lo).max() * 1.45
    x0 = int(max(0, (center[0] - size / 2) * 448))
    y0 = int(max(0, (center[1] - size / 2) * 448))
    x1 = int(min(448, (center[0] + size / 2) * 448))
    y1 = int(min(448, (center[1] + size / 2) * 448))
    crop = cv2.resize(rgb[y0:y1, x0:x1], (448, 448))
    points, variances = glr(crop, model)
    points = points * np.array([(x1 - x0) / 448, (y1 - y0) / 448]) \
        + np.array([x0 / 448, y0 / 448])
    return points, variances


def region_labels(metadata: pathlib.Path, npz: pathlib.Path) -> np.ndarray:
    """Anatomical region per GLR landmark from GNM vertex groups."""
    meta = json.loads(metadata.read_text())
    indices = np.array(
        meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])
    head = np.load(npz)
    names = list(head["vertex_group_names"])
    groups = head["vertex_groups"][:, indices]
    # Priority order: specific regions before generic skin.
    priority = [
        ("eyes", "iris ring"), ("tongue", "tongue"), ("teeth", "teeth"),
        ("upper_lip", "lips"), ("lower_lip", "lips"),
        ("left_orbital_region", "orbital"), ("right_orbital_region", "orbital"),
        ("left_brow_region", "brow"), ("middle_brow_region", "brow"),
        ("right_brow_region", "brow"), ("nose_region", "nose"),
        ("left_cheek_region", "cheek"), ("right_cheek_region", "cheek"),
    ]
    labels = np.full(len(indices), "skin/other", dtype=object)
    for group, label in reversed(priority):
        labels[groups[names.index(group)] > 0.5] = label
    return labels


def procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Similarity-align source xy onto target xy (canonical landmarks)."""
    src, tgt = source - source.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(src.T @ tgt)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    scale = np.trace(src @ rotation @ tgt.T) / np.trace(src @ src.T)
    return scale * (src @ rotation) + target.mean(0)


def triangle_areas(points: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    tri = points[simplices]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def voronoi_cells(points: np.ndarray):
    """Finite Voronoi cells clipped to the unit square, with areas."""
    vor = Voronoi(points)
    cells, areas = [], []
    for region_index in vor.point_region:
        region = vor.regions[region_index]
        if not region or -1 in region:
            continue
        polygon = vor.vertices[region]
        if polygon.min() < -0.05 or polygon.max() > 1.05:
            continue
        cells.append(polygon)
        x, y = polygon[:, 0], polygon[:, 1]
        areas.append(0.5 * abs(np.dot(x, np.roll(y, -1)) -
                               np.dot(y, np.roll(x, -1))))
    return cells, np.array(areas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neutral", required=True, type=pathlib.Path)
    parser.add_argument("--expressive", required=True, type=pathlib.Path)
    parser.add_argument("--landmarker", required=True, type=pathlib.Path)
    parser.add_argument("--glr-model", required=True, type=pathlib.Path)
    parser.add_argument("--glr-metadata", type=pathlib.Path)
    parser.add_argument("--gnm-npz", type=pathlib.Path)
    parser.add_argument("--frame", type=int, default=45)
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("fixtures/layer_viz.png"))
    args = parser.parse_args()

    neutral_rgb = read_frame(args.neutral, args.frame)
    rgb = read_frame(args.expressive, args.frame)
    emotion = EMOTION_NAMES.get(args.expressive.name.split("-")[2], "?")

    mp_points, blendshapes = mediapipe(rgb, args.landmarker)
    mp_neutral, _ = mediapipe(neutral_rgb, args.landmarker)
    glr_points, variances = glr_on_roi(rgb, mp_points, args.glr_model)
    glr_neutral, _ = glr_on_roi(neutral_rgb, mp_neutral, args.glr_model)
    labels = (region_labels(args.glr_metadata, args.gnm_npz)
              if args.glr_metadata and args.gnm_npz
              else np.full(len(glr_points), "landmark", dtype=object))

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle(f"L1 measurements / L2 derived signals — {emotion} frame "
                 f"(RAVDESS local evaluation, not redistributable)",
                 fontsize=14)

    def image_ax(ax, title):
        ax.imshow(rgb, extent=[0, 1, 1, 0])
        ax.set_xlim(0, 1); ax.set_ylim(1, 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)

    # L1: MediaPipe landmarks, iris highlighted (last 10 points).
    ax = axes[0, 0]; image_ax(ax, "L1 MediaPipe 478 landmarks")
    ax.scatter(mp_points[:468, 0], mp_points[:468, 1], s=2, c="cyan")
    ax.scatter(mp_points[468:, 0], mp_points[468:, 1], s=18, c="red",
               label="iris (10)")
    ax.legend(loc="lower right", fontsize=8)

    # L1: GLR landmarks by region.
    ax = axes[0, 1]; image_ax(ax, "L1 GNM GLR 729 landmarks by region")
    for label in sorted(set(labels)):
        sel = labels == label
        ax.scatter(glr_points[sel, 0], glr_points[sel, 1], s=3, label=label)
    ax.legend(loc="lower right", fontsize=7, markerscale=2)

    # L1: blendshapes.
    ax = axes[0, 2]
    top = sorted(blendshapes.items(), key=lambda kv: -kv[1])[:15]
    ax.barh([k for k, _ in top][::-1], [v for _, v in top][::-1])
    ax.set_xlim(0, 1); ax.set_title("L1 MediaPipe blendshapes (top 15)")

    # L1: GLR uncertainty.
    ax = axes[1, 0]; image_ax(ax, "L1 GLR per-landmark uncertainty")
    sc = ax.scatter(glr_points[:, 0], glr_points[:, 1], s=6,
                    c=np.log10(variances + 1e-9), cmap="magma")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="log10 variance")

    # L2: canonical landmarks (Procrustes to neutral).
    ax = axes[1, 1]
    canonical = procrustes(mp_points[:, :2], mp_neutral[:, :2])
    ax.scatter(mp_neutral[:, 0], mp_neutral[:, 1], s=2, c="gray",
               label="neutral")
    ax.scatter(canonical[:, 0], canonical[:, 1], s=2, c="tab:orange",
               label="expressive, aligned")
    ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("L2 canonical landmarks (Procrustes)")
    ax.legend(fontsize=8)

    # L2: Delaunay strain vs neutral. Face-region points only:
    # tongue/teeth/neck triangles cross anatomical boundaries and
    # dominate the statistic with correspondence noise.
    ax = axes[1, 2]; image_ax(ax, "L2 Delaunay strain (area change)")
    lo, hi = mp_points[:, :2].min(0), mp_points[:, :2].max(0)
    face_mask = (~np.isin(labels, ["tongue", "teeth"])
                 & (glr_points[:, 0] > lo[0] - 0.03)
                 & (glr_points[:, 0] < hi[0] + 0.03)
                 & (glr_points[:, 1] > lo[1] - 0.03)
                 & (glr_points[:, 1] < hi[1] + 0.03))
    tri = Delaunay(glr_neutral[face_mask])
    aligned = procrustes(glr_points, glr_neutral)[face_mask]
    glr_neutral_face = glr_neutral[face_mask]
    ratio = np.log(triangle_areas(aligned, tri.simplices) /
                   np.maximum(triangle_areas(glr_neutral_face, tri.simplices), 1e-9))
    clip = np.percentile(np.abs(ratio), 95)
    polys = PolyCollection(aligned[tri.simplices], array=np.clip(ratio, -clip, clip),
                           cmap="RdBu_r", alpha=0.75, linewidths=0)
    ax.add_collection(polys)
    fig.colorbar(polys, ax=ax, shrink=0.8, label="log area ratio")

    # L2: Voronoi cells by area.
    ax = axes[2, 0]; image_ax(ax, "L2 Voronoi cells (area)")
    cells, areas = voronoi_cells(glr_points[face_mask])
    keep = areas <= np.percentile(areas, 98)
    cells = [c for c, k in zip(cells, keep) if k]
    areas = areas[keep]
    polys = PolyCollection(cells, array=np.log10(areas + 1e-9),
                           cmap="viridis", alpha=0.55,
                           edgecolors="white", linewidths=0.2)
    ax.add_collection(polys)
    fig.colorbar(polys, ax=ax, shrink=0.8, label="log10 cell area")

    # L2: pseudo-depth iso-contours.
    ax = axes[2, 1]; image_ax(ax, "L2 iso-contours (MediaPipe pseudo-depth z)")
    grid_x, grid_y = np.mgrid[0:1:100j, 0:1:100j]
    grid_z = griddata(mp_points[:, :2], mp_points[:, 2],
                      (grid_x, grid_y), method="cubic")
    ax.contour(grid_x, grid_y, grid_z, levels=14, cmap="plasma", linewidths=0.8)

    # L2: symmetry field (mirror-overlay distance).
    ax = axes[2, 2]; image_ax(ax, "L2 symmetry field (mirror distance)")
    center_x = mp_points[:, 0].mean()
    mirrored = mp_points[:, :2].copy()
    mirrored[:, 0] = 2 * center_x - mirrored[:, 0]
    dist = np.sqrt(((mp_points[None, :, :2] - mirrored[:, None, :]) ** 2)
                   .sum(-1)).min(1)
    sc = ax.scatter(mp_points[:, 0], mp_points[:, 1], s=6, c=dist, cmap="inferno")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="nearest mirrored point dist")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")
    print(f"blendshape top: {top[:5]}")
    print(f"GLR variance median {np.median(variances):.2e} "
          f"p95 {np.percentile(variances, 95):.2e}")
    print(f"strain |log ratio| median {np.median(np.abs(ratio)):.3f} "
          f"p95 {np.percentile(np.abs(ratio), 95):.3f}")
    print(f"symmetry distance median {np.median(dist):.4f} "
          f"p95 {np.percentile(dist, 95):.4f}")


if __name__ == "__main__":
    main()
