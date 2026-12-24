#!/usr/bin/env python3
"""Live-bias fix candidates: app-estimator audio retrain + calibration-
robust face training. Dev = actors 1065-1080 (train on 1001-1064);
val 1081-1091 touched only in --final report after protocol choice.

Audio segment protocol (app + training identical): trailing 2.5 s span
ending at the last VAD-voiced frame, features = exact port of the app
streaming estimator (live_bias_eval.app_frames/app_window_features).
No voiced frames -> no audio estimate in app (silence gate), so no
silence rows are trained.

Face calibration modes: enrolled (per-actor neutral, shipped),
population (asset default), mixed (half clips each, deterministic).
"""
import argparse
import json
import os
import pathlib
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from export_phase2_models import (  # noqa: E402
    LABELS, actor_scale, audio_a2, calibrate, load_pools,
    pooled_neutral_stats, to_probs, train_hgb)
from app_audio_features import extract_audio  # noqa: E402
from live_bias_eval import (  # noqa: E402
    acc, fuse, per_class, pred_dist)


# ---- calibration transforms (train-pool stats, applied to any pool) ----
def face_transform(X, y, act, level, mode, pop_mean, pop_std, glob,
                   rng=None):
    """mode: enrolled | population | mixed. GNM (level=383, scale) or
    blendshape (level=52, glob=None -> no scaling)."""
    if mode == "enrolled":
        Xc = calibrate(X, y, act, level)
        if glob is None:
            return Xc
        return actor_scale(Xc, y, act)[0]
    if mode == "population":
        x = X.copy()
        x[:, :level] -= pop_mean[:level]
        if glob is None:
            return x
        denom = np.sqrt(0.5 * pop_std ** 2 + 0.5 * glob ** 2) + 1e-9
        return x / denom * glob
    if mode == "mixed":
        enr = face_transform(X, y, act, level, "enrolled",
                             pop_mean, pop_std, glob)
        pop = face_transform(X, y, act, level, "population",
                             pop_mean, pop_std, glob)
        pick = rng.random(len(X)) < 0.5
        out = pop.copy()
        out[pick] = enr[pick]
        return out
    raise ValueError(mode)


def audio_transform(X, y, act, mode, pop_mean, pop_std, glob, rng=None):
    if mode == "enrolled":
        return audio_a2(X, y, act)[0]
    if mode == "population":
        denom = np.sqrt(0.5 * pop_std ** 2 + 0.5 * glob ** 2) + 1e-9
        return (X - pop_mean) / denom * glob
    if mode == "mixed":
        enr = audio_transform(X, y, act, "enrolled", pop_mean, pop_std,
                              glob)
        pop = audio_transform(X, y, act, "population", pop_mean, pop_std,
                              glob)
        pick = rng.random(len(X)) < 0.5
        out = pop.copy()
        out[pick] = enr[pick]
        return out
    raise ValueError(mode)


def run_split(root, train_actors, eval_actors, audio_x, meta):
    pools, _ = load_pools(root)
    # rebuild pools by actor from meta order
    all_rows = {"gnm": [], "bs": [], "y": [], "act": []}
    # load_pools gives train(1001-1080)+val(1081-1091) in meta order
    for split in ("train", "val"):
        p = pools[split]
        all_rows["gnm"].append(p["gnm"])
        all_rows["bs"].append(p["bs"])
        all_rows["y"].append(p["y"])
        all_rows["act"].append(p["act"])
    G = np.vstack(all_rows["gnm"])
    B = np.vstack(all_rows["bs"])
    y = np.concatenate(all_rows["y"])
    act = np.concatenate(all_rows["act"])
    assert len(y) == len(meta) == len(audio_x)
    tr = np.isin(act, list(train_actors))
    ev = np.isin(act, list(eval_actors))
    rng = np.random.default_rng(20261224)

    gnm_pop_mean, _ = pooled_neutral_stats(G[tr], y[tr], act[tr])
    _, gnm_pop_std = pooled_neutral_stats(
        calibrate(G[tr], y[tr], act[tr], 383), y[tr], act[tr])
    gnm_glob = actor_scale(calibrate(G[tr], y[tr], act[tr], 383),
                           y[tr], act[tr])[1]
    bs_pop_mean, _ = pooled_neutral_stats(B[tr], y[tr], act[tr])
    aud_pop_mean, aud_pop_std = pooled_neutral_stats(
        audio_x[tr], y[tr], act[tr])
    aud_glob = audio_x[tr].std(0)

    R = {"n_train": int(tr.sum()), "n_eval": int(ev.sum())}
    probs = {}
    for mode in ("enrolled", "population", "mixed"):
        g_tr = face_transform(G[tr], y[tr], act[tr], 383, mode,
                              gnm_pop_mean, gnm_pop_std, gnm_glob, rng)
        b_tr = face_transform(B[tr], y[tr], act[tr], 52, mode,
                              bs_pop_mean, None, None, rng)
        a_tr = audio_transform(audio_x[tr], y[tr], act[tr], mode,
                               aud_pop_mean, aud_pop_std, aud_glob, rng)
        g_clf, g_sel = train_hgb(g_tr, y[tr])
        ok = ~np.isnan(b_tr[:, 0])
        b_clf, b_sel = train_hgb(b_tr[ok], y[tr][ok])
        a_clf = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, C=0.5))
        a_clf.fit(a_tr, y[tr])
        for eval_mode in ("enrolled", "population"):
            g_ev = face_transform(G[ev], y[ev], act[ev], 383, eval_mode,
                                  gnm_pop_mean, gnm_pop_std, gnm_glob)
            b_ev = face_transform(B[ev], y[ev], act[ev], 52, eval_mode,
                                  bs_pop_mean, None, None)
            a_ev = audio_transform(audio_x[ev], y[ev], act[ev], eval_mode,
                                   aud_pop_mean, aud_pop_std, aud_glob)
            pg = to_probs(g_clf, np.nan_to_num(g_ev[:, g_sel]))
            pb = to_probs(b_clf, np.nan_to_num(b_ev[:, b_sel]))
            pa = to_probs(a_clf, a_ev)
            key = f"train_{mode}/eval_{eval_mode}"
            probs[key] = (pg, pb, pa)
            if mode == "enrolled" and eval_mode == "enrolled":
                # App enrollment proxy: neutral stats from only 4
                # segment rows per actor (10 s enrollment = 4 chunks).
                X = audio_x[ev].copy()
                for a in sorted(set(act[ev])):
                    neu = np.where((act[ev] == a) & (y[ev] == "NEUTRAL"))[0][:4]
                    rows = audio_x[ev][neu]
                    mu, sd0 = rows.mean(0), rows.std(0)
                    sd = np.sqrt(0.5 * sd0 ** 2 + 0.5 * aud_glob ** 2) + 1e-9
                    idx = act[ev] == a
                    X[idx] = (audio_x[ev][idx] - mu) / sd * aud_glob
                pa4 = to_probs(a_clf, X)
                R["audio_enroll_4rows_proxy"] = {
                    "audio_app_segment": acc(pa4, y[ev]),
                    "gnm_fused": acc(fuse(pg, pa4), y[ev]),
                    "bs_fused": acc(fuse(pb, pa4), y[ev]),
                }
            R[key] = {
                "gnm_face": acc(pg, y[ev]), "bs_face": acc(pb, y[ev]),
                "audio_app_segment": acc(pa, y[ev]),
                "gnm_fused": acc(fuse(pg, pa), y[ev]),
                "bs_fused": acc(fuse(pb, pa), y[ev]),
                "gnm_fused_pred": pred_dist(fuse(pg, pa)),
                "gnm_fused_per_class": per_class(fuse(pg, pa), y[ev]),
                "bs_fused_per_class": per_class(fuse(pb, pa), y[ev]),
                "audio_pred": pred_dist(pa),
            }
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true",
                    help="also report val 1081-1091 (train 1001-1080)")
    args = ap.parse_args()
    root = pathlib.Path(args.harness)
    meta = json.load(open(root / "phase2" / "meta.json"))
    # meta order = train rows then val rows? load_pools filters by split
    # preserving meta order within split; meta itself is filename-sorted
    # (actor order), so train-then-val == meta order.
    meta_sorted = sorted(meta, key=lambda m: (m["split"] != "train",
                                              m["file"]))
    cache = root / "live_bias_audio_segment.npz"
    audio_x, nvoiced = extract_audio(root, meta_sorted, cache)
    print("audio segment features", audio_x.shape,
          "zero-voiced clips", int((nvoiced == 0).sum()), flush=True)
    R = {"dev_1065_1080": run_split(root, range(1001, 1065),
                                    range(1065, 1081), audio_x,
                                    meta_sorted)}
    if args.final:
        R["val_1081_1091"] = run_split(root, range(1001, 1081),
                                       range(1081, 1092), audio_x,
                                       meta_sorted)
    pathlib.Path(args.out).write_text(json.dumps(R, indent=1))
    for split, res in R.items():
        print(split, "n_train", res["n_train"], "n_eval", res["n_eval"])
        for k, v in res.items():
            if isinstance(v, dict) and "gnm_face" in v:
                print(f"  {k:38s} gnm {v['gnm_face']:.3f} bs "
                      f"{v['bs_face']:.3f} aud {v['audio_app_segment']:.3f} "
                      f"fusedG {v['gnm_fused']:.3f} fusedB "
                      f"{v['bs_fused']:.3f} NEUrecG "
                      f"{v['gnm_fused_per_class']['NEUTRAL']:.3f}")


if __name__ == "__main__":
    main()
