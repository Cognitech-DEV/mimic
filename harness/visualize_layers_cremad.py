"""L1/L2 layer visualization on CREMA-D frames (redistributable).

Same 3x3 panel grid as visualize_layers.py, but the source is
CREMA-D (Open Database License ODbL 1.0; individual contents under
the Database Contents License DbCL 1.0), so the derived figures may
be committed to results/ with attribution — unlike the RAVDESS
version, which stays local.

One actor, one sentence, six emotions (NEU/HAP/SAD/ANG/FEA/DIS),
high intensity where available. Peak frame per clip = sampled frame
with the largest summed blendshape activation. Neutral clip of the
same actor/sentence is the L2 reference.

Run from harness/ with local assets, e.g.:
  python visualize_layers_cremad.py \
    --cremad-dir /path/to/crema-d/VideoFlash \
    --landmarker /path/to/face_landmarker.task \
    --glr-model /path/to/model_fp16.tflite \
    --glr-metadata /path/to/metadata.json \
    --gnm-npz /path/to/gnm_head.npz \
    --out-dir ../results/layer-viz-cremad
"""
import argparse
import pathlib
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from scipy.interpolate import griddata
from scipy.spatial import Delaunay

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from visualize_layers import (  # noqa: E402
    glr_on_roi, mediapipe, procrustes, region_labels, triangle_areas,
    voronoi_cells,
)

EMOTIONS = ["NEU", "HAP", "SAD", "ANG", "FEA", "DIS"]


def read_frames(clip: pathlib.Path, step: int = 6):
    cap = cv2.VideoCapture(str(clip))
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            h, w = frame.shape[:2]
            side = min(h, w)
            crop = frame[(h - side) // 2:(h - side) // 2 + side,
                         (w - side) // 2:(w - side) // 2 + side]
            frames.append((idx, cv2.cvtColor(
                cv2.resize(crop, (448, 448)), cv2.COLOR_BGR2RGB)))
        idx += 1
    cap.release()
    if not frames:
        raise SystemExit(f"no frames in {clip}")
    return frames


def peak_frame(clip, landmarker):
    """Sampled frame with max summed blendshape activation."""
    best = None
    for idx, rgb in read_frames(clip):
        try:
            points, blend = mediapipe(rgb, landmarker)
        except SystemExit:
            continue
        score = sum(blend.values())
        if best is None or score > best[0]:
            best = (score, idx, rgb, points, blend)
    if best is None:
        raise SystemExit(f"no face in {clip}")
    return best  # score, frame_idx, rgb, mp_points, blendshapes


def panel(fig_title, rgb, mp_points, blend, glr_points, variances,
          labels, mp_neutral, glr_neutral, out):
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle(fig_title, fontsize=13)

    def image_ax(ax, title):
        ax.imshow(rgb, extent=[0, 1, 1, 0])
        ax.set_xlim(0, 1); ax.set_ylim(1, 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)

    ax = axes[0, 0]; image_ax(ax, "L1 MediaPipe 478 landmarks")
    ax.scatter(mp_points[:468, 0], mp_points[:468, 1], s=2, c="cyan")
    ax.scatter(mp_points[468:, 0], mp_points[468:, 1], s=18, c="red",
               label="iris (10)")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[0, 1]; image_ax(ax, "L1 GNM GLR 729 landmarks by region")
    for label in sorted(set(labels)):
        sel = labels == label
        ax.scatter(glr_points[sel, 0], glr_points[sel, 1], s=3, label=label)
    ax.legend(loc="lower right", fontsize=7, markerscale=2)

    ax = axes[0, 2]
    top = sorted(blend.items(), key=lambda kv: -kv[1])[:15]
    ax.barh([k for k, _ in top][::-1], [v for _, v in top][::-1])
    ax.set_xlim(0, 1); ax.set_title("L1 MediaPipe blendshapes (top 15)")

    ax = axes[1, 0]; image_ax(ax, "L1 GLR per-landmark uncertainty")
    sc = ax.scatter(glr_points[:, 0], glr_points[:, 1], s=6,
                    c=np.log10(variances + 1e-9), cmap="magma")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="log10 variance")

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

    ax = axes[1, 2]; image_ax(ax, "L2 Delaunay strain (area change)")
    lo, hi = mp_points[:, :2].min(0), mp_points[:, :2].max(0)
    face_mask = (~np.isin(labels, ["tongue", "teeth"])
                 & (glr_points[:, 0] > lo[0] - 0.03)
                 & (glr_points[:, 0] < hi[0] + 0.03)
                 & (glr_points[:, 1] > lo[1] - 0.03)
                 & (glr_points[:, 1] < hi[1] + 0.03))
    tri = Delaunay(glr_neutral[face_mask])
    aligned = procrustes(glr_points, glr_neutral)[face_mask]
    ratio = np.log(triangle_areas(aligned, tri.simplices) /
                   np.maximum(triangle_areas(glr_neutral[face_mask],
                                             tri.simplices), 1e-9))
    clip = np.percentile(np.abs(ratio), 95) or 1.0
    polys = PolyCollection(aligned[tri.simplices],
                           array=np.clip(ratio, -clip, clip),
                           cmap="RdBu_r", alpha=0.75, linewidths=0)
    ax.add_collection(polys)
    fig.colorbar(polys, ax=ax, shrink=0.8, label="log area ratio")

    ax = axes[2, 0]; image_ax(ax, "L2 Voronoi cells (area)")
    cells, areas = voronoi_cells(glr_points[face_mask])
    keep = areas <= np.percentile(areas, 98)
    cells = [c for c, k in zip(cells, keep) if k]
    polys = PolyCollection(cells, array=np.log10(areas[keep] + 1e-9),
                           cmap="viridis", alpha=0.55,
                           edgecolors="white", linewidths=0.2)
    ax.add_collection(polys)
    fig.colorbar(polys, ax=ax, shrink=0.8, label="log10 cell area")

    ax = axes[2, 1]; image_ax(ax, "L2 iso-contours (MediaPipe pseudo-depth z)")
    grid_x, grid_y = np.mgrid[0:1:100j, 0:1:100j]
    grid_z = griddata(mp_points[:, :2], mp_points[:, 2],
                      (grid_x, grid_y), method="cubic")
    ax.contour(grid_x, grid_y, grid_z, levels=14, cmap="plasma",
               linewidths=0.8)

    ax = axes[2, 2]; image_ax(ax, "L2 symmetry field (mirror distance)")
    center_x = mp_points[:, 0].mean()
    mirrored = mp_points[:, :2].copy()
    mirrored[:, 0] = 2 * center_x - mirrored[:, 0]
    dist = np.sqrt(((mp_points[None, :, :2] - mirrored[:, None, :]) ** 2)
                   .sum(-1)).min(1)
    sc = ax.scatter(mp_points[:, 0], mp_points[:, 1], s=6, c=dist,
                    cmap="inferno")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="nearest mirrored point dist")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return {"strain_median": float(np.median(np.abs(ratio))),
            "var_median": float(np.median(variances)),
            "sym_median": float(np.median(dist))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cremad-dir", required=True, type=pathlib.Path)
    p.add_argument("--actor", default="1001")
    p.add_argument("--sentence", default="IEO")
    p.add_argument("--landmarker", required=True, type=pathlib.Path)
    p.add_argument("--glr-model", required=True, type=pathlib.Path)
    p.add_argument("--glr-metadata", required=True, type=pathlib.Path)
    p.add_argument("--gnm-npz", required=True, type=pathlib.Path)
    p.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clips = {}
    for emo in EMOTIONS:
        level = "XX" if emo == "NEU" else "HI"
        clips[emo] = args.cremad_dir / \
            f"{args.actor}_{args.sentence}_{emo}_{level}.flv"

    labels = region_labels(args.glr_metadata, args.gnm_npz)
    _, n_idx, n_rgb, mp_neutral, _ = peak_frame(clips["NEU"],
                                                args.landmarker)
    glr_neutral, _ = glr_on_roi(n_rgb, mp_neutral, args.glr_model)
    print(f"NEU {clips['NEU'].name} frame {n_idx}")

    rows, thumbs = [], []
    for emo in EMOTIONS:
        score, idx, rgb, mp_points, blend = peak_frame(
            clips[emo], args.landmarker)
        glr_points, variances = glr_on_roi(rgb, mp_points, args.glr_model)
        out = args.out_dir / f"{emo.lower()}_{clips[emo].stem}.png"
        stats = panel(
            f"L1/L2 layers — CREMA-D {clips[emo].name} peak frame {idx} "
            f"(ODbL, see README)",
            rgb, mp_points, blend, glr_points, variances, labels,
            mp_neutral, glr_neutral, out)
        top = max(blend.items(), key=lambda kv: kv[1])
        rows.append((emo, clips[emo].name, idx, top, stats))
        thumbs.append((emo, rgb, mp_points, glr_points))
        print(emo, clips[emo].name, "frame", idx, "top", top, stats)

    # Overview contact sheet: frame + MP + GLR per emotion.
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, (emo, rgb, mp_points, glr_points) in zip(
            axes.ravel(), thumbs):
        ax.imshow(rgb, extent=[0, 1, 1, 0])
        ax.scatter(mp_points[:, 0], mp_points[:, 1], s=1.5, c="cyan",
                   label="MediaPipe 478")
        ax.scatter(glr_points[:, 0], glr_points[:, 1], s=1.5,
                   c="orange", label="GLR 729")
        ax.set_xlim(0, 1); ax.set_ylim(1, 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(emo)
    axes.ravel()[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"CREMA-D actor {args.actor} sentence {args.sentence} "
                 f"peak frames — MediaPipe vs GNM GLR landmarks (ODbL)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out_dir / "overview.png", dpi=130)
    print("saved overview +", len(rows), "panels")


if __name__ == "__main__":
    main()
