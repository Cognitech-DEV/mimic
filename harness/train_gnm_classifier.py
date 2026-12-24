"""Train shipped GNM-expression emotion classifier (license-clean).

Training data: CREMA-D only (ODbL/DbCL), actors 1001-1015, using
solver coefficients precomputed by the GLR pipeline
(cremad_glr_solved/ + cremad_v2_glr_solved/ in the harness data dir).
Validation: frozen actors 1016-1020 (cremad_val_glr_solved/), zero
tuning. No RAVDESS (CC BY-NC-SA) data: weights are distributable
with the Apache-2.0 app; attribution in NOTICE.

Features: per-clip mean + |peak| of the 350 free expression
coefficients (tongue/iris/pupil locked), matching the app's 3 s
window feature construction. Model: multinomial logistic regression
on standardized features, exported as JSON for the app.

Usage: python3 train_gnm_classifier.py <harness_data_dir> <out_json>
"""
import glob
import json
import pathlib
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LABELS = {"ANG": "ANGRY", "DIS": "DISGUST", "FEA": "FEAR",
          "HAP": "HAPPY", "NEU": "NEUTRAL", "SAD": "SAD"}
ORDER = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]


def load(dirs):
    X, y, actors = [], [], []
    for d in dirs:
        for f in sorted(glob.glob(str(pathlib.Path(d) / "*.npz"))):
            name = pathlib.Path(f).stem
            parts = name.split("_")
            if parts[2] not in LABELS:
                continue
            c = np.load(f)["cold"]  # (frames, 383)
            if len(c) == 0:
                continue
            X.append(np.concatenate([c.mean(0), np.abs(c).max(0)]))
            y.append(LABELS[parts[2]])
            actors.append(parts[0])
    return np.array(X), np.array(y), np.array(actors)


def main():
    root = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    # Free dims: coefficient columns that ever move (locked dims are 0).
    Xtr, ytr, _ = load([root / "cremad_glr_solved",
                        root / "cremad_v2_glr_solved"])
    Xva, yva, _ = load([root / "cremad_val_glr_solved"])
    free = np.where(np.abs(Xtr[:, :383]).max(0) > 0)[0]
    cols = np.concatenate([free, free + 383])
    Xtr, Xva = Xtr[:, cols], Xva[:, cols]
    print(f"train {Xtr.shape} val {Xva.shape} free dims {len(free)}")

    # K=100 top-variance features, C=0.01: selected by actor-disjoint
    # CV inside the training actors (best of K in {50,100,200,700} x
    # C in {0.01,0.1,1}); validation actors never used for selection.
    sel = np.argsort(-Xtr.var(0))[:100]
    sel.sort()
    Xtr, Xva = Xtr[:, sel], Xva[:, sel]
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.01, max_iter=2000)
    clf.fit(scaler.transform(Xtr), ytr)
    for name, X, y in [("train", Xtr, ytr), ("val1016-1020", Xva, yva)]:
        pred = clf.predict(scaler.transform(X))
        acc = (pred == y).mean()
        per = {lab: float((pred[y == lab] == lab).mean()) for lab in ORDER}
        print(name, f"acc={acc:.4f}", {k: round(v, 3) for k, v in per.items()})

    # Reorder coef rows to ORDER.
    rows = [list(clf.classes_).index(lab) for lab in ORDER]
    payload = {
        "labels": ORDER,
        "freeIndices": free.astype(int).tolist(),
        "selectedFeatures": sel.astype(int).tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[rows].tolist(),
        "intercept": clf.intercept_[rows].tolist(),
        "provenance": "CREMA-D actors 1001-1015 only (ODbL/DbCL); "
                      "GNM expression mean+|peak| 350 free dims; "
                      "no RAVDESS data",
    }
    out.write_text(json.dumps(payload))
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
