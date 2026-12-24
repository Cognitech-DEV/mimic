#!/usr/bin/env python3
"""Export the phase-2 main config into the shipped app asset (v2).

Face: phase-2 pair-1 main config (results/phase2-pair1/): CREMA-D
actors 1001-1080 only (ODbL/DbCL, no RAVDESS), mean+peak,
HistGradientBoosting (150 iter, lr 0.08, 15 leaves, top-200 variance
features), late log-linear fusion w=0.5.

Live-bias fix (2026-12-24, results/live-bias/): the v1 asset shipped
one model per modality trained under per-actor neutral enrollment,
but live unenrolled use fed population-default calibration into it
(NEUTRAL recall ~10-17%) and the audio model was trained on librosa
whole-clip features while the app feeds a streaming estimator over a
blind trailing 4 s window (FEAR ~99% of predictions). V2 therefore
ships, per modality, TWO models: enrolled-calibration and
population-calibration, selected in-app by enrollment state; and the
audio logreg is trained on the app estimator itself
(app_audio_features.py, exact port) over the live segment protocol
(trailing 2.5 s ending at the last voiced frame; no speech -> no
audio estimate in-app). Validation actors 1081-1091 are used only to
verify exported traversal and report numbers; no tuning on them
(protocol choices were made on dev actors 1065-1080).

Output: compact binary asset `phase2_models.bin` (format documented
in emotion/Phase2Models.kt), a synthetic-input consistency fixture
for the Kotlin unit test, and a verification report JSON.
Run from the harness dir holding phase2/ (pop-os).
"""
import argparse
import json
import pathlib
import struct
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

LABELS = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]


def load_pools(root):
    p2 = root / "phase2"
    meta = json.load(open(p2 / "meta.json"))
    audio = {r["file"]: r["x"] for r in json.load(open(p2 / "audio.json"))}
    pools, bs_names = {}, None
    for split in ["train", "val"]:
        rows = [m for m in meta if m["split"] == split]
        gnm, bs, aud = [], [], []
        for m in rows:
            stem = pathlib.Path(m["file"]).stem
            s = np.load(p2 / "glr_solved" / (stem + ".npz"))["cold"].astype(np.float64)
            gnm.append(np.concatenate([s.mean(0), np.abs(s).max(0)]))
            z = np.load(p2 / "mp" / (stem + ".npz"), allow_pickle=True)
            if int(z["frames"]) == 0:
                bs.append(np.full(104, np.nan))
            else:
                bs.append(np.concatenate([z["mean"], z["peak"]]).astype(np.float64))
                if bs_names is None:
                    bs_names = [str(n) for n in z["names"]]
            aud.append(audio[m["file"]])
        pools[split] = dict(
            y=np.array([m["emotion"] for m in rows]),
            act=np.array([m["actor"] for m in rows]),
            gnm=np.array(gnm), bs=np.array(bs), aud=np.array(aud, dtype=np.float64))
    return pools, bs_names


# --- transforms identical to phase2_pair1_eval.py ---
def calibrate(X, y, actors, level):
    Xc = X.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == "NEUTRAL"))[0]
        if len(neu) == 0:
            continue
        for i in np.where(actors == a)[0]:
            if y[i] == "NEUTRAL" and len(neu) > 1:
                m = (np.nansum(X[neu, :level], 0)
                     - np.nan_to_num(X[i, :level])) / (len(neu) - 1)
            else:
                m = np.nanmean(X[neu, :level], 0)
            Xc[i, :level] = X[i, :level] - m
    return Xc


def actor_scale(Xc, y, actors):
    out = Xc.copy()
    glob = np.nanstd(Xc, 0) + 1e-9
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == "NEUTRAL"))[0]
        if len(neu) == 0:
            continue
        s = np.sqrt(0.5 * np.nanstd(Xc[neu], 0) ** 2 + 0.5 * glob ** 2) + 1e-9
        out[actors == a] = Xc[actors == a] / s * glob
    return out, glob


def audio_a2(Xa, y, actors):
    out = Xa.copy()
    glob = Xa.std(0)
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == "NEUTRAL"))[0]
        for i in np.where(actors == a)[0]:
            others = neu[neu != i] if y[i] == "NEUTRAL" else neu
            mu = Xa[others].mean(0)
            sd = np.sqrt(0.5 * Xa[others].std(0) ** 2 + 0.5 * glob ** 2) + 1e-9
            out[i] = (Xa[i] - mu) / sd * glob
    return out, glob


def pooled_neutral_stats(X, y, actors):
    """Population defaults: neutral mean + RMS-pooled within-actor std."""
    neu = y == "NEUTRAL"
    mean = np.nanmean(X[neu], 0)
    var_sum, n = np.zeros(X.shape[1]), 0
    for a in sorted(set(actors)):
        idx = np.where((actors == a) & neu)[0]
        if len(idx) > 1:
            var_sum += np.nanvar(X[idx], 0) * (len(idx) - 1)
            n += len(idx) - 1
    return mean, np.sqrt(var_sum / max(n, 1))


def select(Xtr, k=200):
    return np.argsort(-np.nanvar(Xtr, 0))[:min(k, Xtr.shape[1])]


def train_hgb(Xtr, ytr):
    sel = select(Xtr)
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                         max_leaf_nodes=15)
    clf.fit(np.nan_to_num(Xtr[:, sel]), ytr)
    return clf, sel


def to_probs(clf, Xte):
    p = clf.predict_proba(Xte)
    out = np.zeros((len(Xte), len(LABELS)))
    for j, c in enumerate(clf.classes_):
        out[:, LABELS.index(c)] = p[:, j]
    return out


def exported_probs(clf, X):
    """Pure traversal of the exported node arrays (what Kotlin does)."""
    raw = np.tile(np.asarray(clf._baseline_prediction, dtype=np.float64).ravel(),
                  (len(X), 1))
    # baseline is per class in clf.classes_ order; reorder to LABELS
    base = np.zeros(len(LABELS))
    for j, c in enumerate(clf.classes_):
        base[LABELS.index(c)] = raw[0, j]
    raw = np.tile(base, (len(X), 1))
    for it in range(len(clf._predictors)):
        for j, c in enumerate(clf.classes_):
            nodes = clf._predictors[it][j].nodes
            idx = np.zeros(len(X), dtype=int)
            for _ in range(64):
                nd = nodes[idx]
                leaf = nd["is_leaf"].astype(bool)
                if leaf.all():
                    break
                go_left = np.where(
                    np.isnan(X[:, 0])[:, None].ravel() & False, False,
                    X[np.arange(len(X)), nd["feature_idx"]]
                    <= nd["num_threshold"])
                # NaN handling mirrors missing_go_to_left (inputs are
                # nan_to_num'd before predict, so this is belt & braces)
                nan = np.isnan(X[np.arange(len(X)), nd["feature_idx"]])
                go_left = np.where(nan, nd["missing_go_to_left"].astype(bool),
                                   go_left)
                idx = np.where(leaf, idx,
                               np.where(go_left, nd["left"], nd["right"]))
            raw[:, LABELS.index(c)] += nodes[idx]["value"]
    e = np.exp(raw - raw.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def pack_f32(buf, arr):
    a = np.asarray(arr, dtype="<f4").ravel()
    buf += struct.pack("<i", len(a)) + a.tobytes()


def pack_hgb(buf, clf, sel, dim, neutral_mean, neutral_std, glob):
    buf += struct.pack("<iii", dim, len(sel), len(neutral_mean))
    buf += np.asarray(sel, dtype="<i2").tobytes()
    pack_f32(buf, neutral_mean)
    pack_f32(buf, neutral_std)
    pack_f32(buf, glob)
    base = np.zeros(len(LABELS))
    bp = np.asarray(clf._baseline_prediction, dtype=np.float64).ravel()
    for j, c in enumerate(clf.classes_):
        base[LABELS.index(c)] = bp[j]
    pack_f32(buf, base)
    n_iter = len(clf._predictors)
    buf += struct.pack("<i", n_iter)
    total_nodes = 0
    for c in LABELS:
        j = list(clf.classes_).index(c)
        for it in range(n_iter):
            nodes = clf._predictors[it][j].nodes
            total_nodes += len(nodes)
            buf += struct.pack("<i", len(nodes))
            for nd in nodes:
                flags = (1 if nd["is_leaf"] else 0) | \
                        (2 if nd["missing_go_to_left"] else 0)
                buf += struct.pack(
                    "<hfhhfb", int(nd["feature_idx"]),
                    float(nd["num_threshold"]), int(nd["left"]),
                    int(nd["right"]), float(nd["value"]), flags)
    return total_nodes


def face_population(X, level, pop_mean, pop_std, glob):
    """Population-default calibration transform (unenrolled live)."""
    x = X.copy()
    x[:, :level] -= pop_mean[:level]
    if glob is None:
        return x
    denom = np.sqrt(0.5 * pop_std ** 2 + 0.5 * glob ** 2) + 1e-9
    return x / denom * glob


def audio_population(X, pop_mean, pop_std, glob):
    denom = np.sqrt(0.5 * pop_std ** 2 + 0.5 * glob ** 2) + 1e-9
    return (X - pop_mean) / denom * glob


def load_audio_segment(root, pools):
    """App-estimator segment features aligned with load_pools rows."""
    from app_audio_features import extract_audio
    meta = json.load(open(root / "phase2" / "meta.json"))
    meta_sorted = sorted(meta, key=lambda m: (m["split"] != "train",
                                              m["file"]))
    x, _ = extract_audio(root, meta_sorted,
                         root / "live_bias_audio_segment.npz")
    n_tr = len(pools["train"]["y"])
    return {"train": x[:n_tr], "val": x[n_tr:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=".")
    ap.add_argument("--asset", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    root = pathlib.Path(args.harness)
    pools, bs_names = load_pools(root)
    tr, va = pools["train"], pools["val"]
    aud_seg = load_audio_segment(root, pools)
    tr_aud, va_aud = aud_seg["train"], aud_seg["val"]

    # --- calibration transforms, both enrollment states ---
    gnm_tr_cal = calibrate(tr["gnm"], tr["y"], tr["act"], 383)
    gnm_va_cal = calibrate(va["gnm"], va["y"], va["act"], 383)
    gnm_tr, gnm_glob = actor_scale(gnm_tr_cal, tr["y"], tr["act"])
    gnm_va, _ = actor_scale(gnm_va_cal, va["y"], va["act"])
    bs_tr = calibrate(tr["bs"], tr["y"], tr["act"], 52)
    bs_va = calibrate(va["bs"], va["y"], va["act"], 52)
    aud_tr, aud_glob = audio_a2(tr_aud, tr["y"], tr["act"])
    aud_va, _ = audio_a2(va_aud, va["y"], va["act"])

    gnm_neu_mean, _ = pooled_neutral_stats(tr["gnm"], tr["y"], tr["act"])
    _, gnm_neu_std = pooled_neutral_stats(gnm_tr_cal, tr["y"], tr["act"])
    bs_neu_mean, _ = pooled_neutral_stats(tr["bs"], tr["y"], tr["act"])
    aud_neu_mean, aud_neu_std = pooled_neutral_stats(
        tr_aud, tr["y"], tr["act"])

    gnm_tr_pop = face_population(tr["gnm"], 383, gnm_neu_mean,
                                 gnm_neu_std, gnm_glob)
    gnm_va_pop = face_population(va["gnm"], 383, gnm_neu_mean,
                                 gnm_neu_std, gnm_glob)
    bs_tr_pop = face_population(tr["bs"], 52, bs_neu_mean, None, None)
    bs_va_pop = face_population(va["bs"], 52, bs_neu_mean, None, None)
    aud_tr_pop = audio_population(tr_aud, aud_neu_mean, aud_neu_std,
                                  aud_glob)
    aud_va_pop = audio_population(va_aud, aud_neu_mean, aud_neu_std,
                                  aud_glob)

    def train_audio(Xtr):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=0.5))
        clf.fit(Xtr, tr["y"])
        return clf

    bs_ok = ~np.isnan(bs_tr[:, 0])
    models = {}
    for state, g_tr, b_tr, a_tr in [
            ("enrolled", gnm_tr, bs_tr, aud_tr),
            ("population", gnm_tr_pop, bs_tr_pop, aud_tr_pop)]:
        g_clf, g_sel = train_hgb(g_tr, tr["y"])
        b_clf, b_sel = train_hgb(b_tr[bs_ok], tr["y"][bs_ok])
        models[state] = dict(gnm=(g_clf, g_sel), bs=(b_clf, b_sel),
                             aud=train_audio(a_tr),
                             g_tr=g_tr, b_tr=b_tr, a_tr=a_tr)

    def acc(p, y):
        return float((np.array(LABELS)[p.argmax(1)] == y).mean())

    def fuse(pf, pa, w=0.5):
        return w * np.log(np.maximum(pf, 1e-6)) + \
            (1 - w) * np.log(np.maximum(pa, 1e-6))

    report = {"labels": LABELS, "asset_version": 2}
    val_X = {
        "enrolled": dict(gnm=gnm_va, bs=bs_va, aud=aud_va),
        "population": dict(gnm=gnm_va_pop, bs=bs_va_pop,
                           aud=aud_va_pop),
    }
    for state in ("enrolled", "population"):
        m = models[state]
        aud_p = to_probs(m["aud"], val_X[state]["aud"])
        entry = {"audio_val": acc(aud_p, va["y"])}
        for name, key in [("gnm", "gnm"), ("blendshape", "bs")]:
            clf, sel = m[key]
            Xva = val_X[state][key]
            sk = to_probs(clf, np.nan_to_num(Xva[:, sel]))
            ex = exported_probs(clf, np.nan_to_num(Xva[:, sel]))
            entry[name] = {
                "face_val": acc(sk, va["y"]),
                "fused_val_w05": acc(fuse(sk, aud_p), va["y"]),
                "export_max_prob_diff_val":
                    float(np.abs(sk - ex).max()),
                "selected_features": int(len(sel)),
            }
        report[state] = entry
        print(state, entry, flush=True)

    buf = bytearray(b"MIM2")
    buf += struct.pack("<i", 2)  # format version (dual calibration)
    buf += struct.pack("<i", len(bs_names))
    for n in bs_names:
        b = n.encode()
        buf += struct.pack("<B", len(b)) + b
    nodes = {}
    for state in ("enrolled", "population"):
        g_clf, g_sel = models[state]["gnm"]
        b_clf, b_sel = models[state]["bs"]
        nodes[f"gnm_{state}"] = pack_hgb(
            buf, g_clf, g_sel, 766, gnm_neu_mean[:383], gnm_neu_std,
            gnm_glob)
        nodes[f"blendshape_{state}"] = pack_hgb(
            buf, b_clf, b_sel, 104, bs_neu_mean[:52], np.zeros(104),
            np.ones(104))
    for state in ("enrolled", "population"):
        clf = models[state]["aud"]
        scaler = clf.named_steps["standardscaler"]
        logreg = clf.named_steps["logisticregression"]
        coef = np.zeros((len(LABELS), 33))
        intercept = np.zeros(len(LABELS))
        for j, c in enumerate(logreg.classes_):
            coef[LABELS.index(c)] = logreg.coef_[j]
            intercept[LABELS.index(c)] = logreg.intercept_[j]
        buf += struct.pack("<i", 33)
        pack_f32(buf, aud_neu_mean)
        pack_f32(buf, aud_neu_std)
        pack_f32(buf, aud_glob)
        pack_f32(buf, scaler.mean_)
        pack_f32(buf, scaler.scale_)
        pack_f32(buf, coef)
        pack_f32(buf, intercept)
    pathlib.Path(args.asset).write_bytes(bytes(buf))
    report["asset_bytes"] = len(buf)
    report["nodes"] = nodes
    report["blendshape_names"] = bs_names

    # Synthetic consistency fixture: Gaussian samples in transformed
    # selected-feature space (no CREMA-D rows leave the harness).
    rng = np.random.default_rng(20261224)
    fixture = {"labels": LABELS}
    for state in ("enrolled", "population"):
        suffix = "" if state == "enrolled" else "_population"
        m = models[state]
        for name, key, Xtr in [("gnm", "gnm", m["g_tr"]),
                               ("blendshape", "bs", m["b_tr"][bs_ok])]:
            clf, sel = m[key]
            Xs = np.nan_to_num(Xtr[:, sel])
            samples = rng.normal(Xs.mean(0), Xs.std(0) + 1e-9,
                                 size=(16, len(sel)))
            fixture[name + suffix] = {
                "inputs": [[float(v) for v in row] for row in samples],
                "probs": [[float(v) for v in row]
                          for row in to_probs(clf, samples)],
            }
        samples = rng.normal(m["a_tr"].mean(0), m["a_tr"].std(0) + 1e-9,
                             size=(16, 33))
        fixture["audio_transformed" + suffix] = {
            "inputs": [[float(v) for v in row] for row in samples],
            "probs": [[float(v) for v in row]
                      for row in to_probs(m["aud"], samples)],
        }
    pathlib.Path(args.fixture).write_text(json.dumps(fixture))
    pathlib.Path(args.report).write_text(json.dumps(report, indent=1))
    print("asset_bytes", len(buf), "nodes", nodes)
    print("DONE")


if __name__ == "__main__":
    main()
