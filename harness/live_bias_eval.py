#!/usr/bin/env python3
"""Live-protocol bias reproduction (2026-12-24 Fold8 FEAR/SAD monopoly).

Reproduces the shipped phase-2 config (export_phase2_models.py, CREMA-D
actors 1001-1080 train / 1081-1091 val) and then perturbs ONE live
protocol factor at a time on the val pool, quantifying each factor's
contribution to the live-vs-harness distribution shift:

  face : population-default calibration vs per-actor enrollment;
         GNM trailing-window / fps subsampling (per-frame sequences);
         enrollment std from 1 s subwindows (app Calibrate protocol).
  audio: exact Python port of the app streaming estimator
         (base/AudioFeatures.kt + emotion/AudioWindowFeatures.kt)
         vs harness librosa whole-clip features, on (a) the clip,
         (b) clip in a 4 s trailing window padded with silence,
         (c) pure silence (no-speech fusion gate check);
         enrollment from 1 s subwindows vs population default.
  fused: w=0.5 log-linear, as shipped; neutral face + silence audio.

Diagnostic only: val actors were consumed for reporting in phase-2
pair 1; no model selection is done on these numbers (fixes are
protocol alignment, chosen a priori). Run on pop-os from harness dir.
"""
import argparse
import json
import pathlib
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from export_phase2_models import (  # noqa: E402
    LABELS, actor_scale, audio_a2, calibrate, load_pools,
    pooled_neutral_stats, select, to_probs, train_hgb)

from app_audio_features import (  # noqa: E402,F401
    FRAME, SR, app_frames, app_window_features, slice_frames)

# ---------- helpers ----------
def acc(p, y):
    return float((np.array(LABELS)[p.argmax(1)] == y).mean())


def pred_dist(p):
    c = np.bincount(p.argmax(1), minlength=len(LABELS)) / len(p)
    return {LABELS[i]: round(float(c[i]), 3) for i in range(len(LABELS))}


def per_class(p, y):
    pred = np.array(LABELS)[p.argmax(1)]
    return {c: round(float((pred[y == c] == c).mean()), 3)
            for c in LABELS if (y == c).any()}


def fuse(pf, pa):
    s = 0.5 * np.log(np.maximum(pf, 1e-6)) + \
        0.5 * np.log(np.maximum(pa, 1e-6))
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=".")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = pathlib.Path(args.harness)
    pools, _ = load_pools(root)
    tr, va = pools["train"], pools["val"]
    meta = json.load(open(root / "phase2" / "meta.json"))
    va_meta = [m for m in meta if m["split"] == "val"]
    R = {"n_val": int(len(va["y"])), "labels": LABELS}

    # ----- train shipped config exactly as export -----
    gnm_tr = actor_scale(calibrate(tr["gnm"], tr["y"], tr["act"], 383),
                         tr["y"], tr["act"])[0]
    gnm_glob = actor_scale(calibrate(tr["gnm"], tr["y"], tr["act"], 383),
                           tr["y"], tr["act"])[1]
    bs_tr = calibrate(tr["bs"], tr["y"], tr["act"], 52)
    aud_tr, aud_glob = audio_a2(tr["aud"], tr["y"], tr["act"])
    gnm_clf, gnm_sel = train_hgb(gnm_tr, tr["y"])
    ok = ~np.isnan(bs_tr[:, 0])
    bs_clf, bs_sel = train_hgb(bs_tr[ok], tr["y"][ok])
    aud_clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=0.5))
    aud_clf.fit(aud_tr, tr["y"])

    def gnm_p(X):
        return to_probs(gnm_clf, np.nan_to_num(X[:, gnm_sel]))

    def bs_p(X):
        return to_probs(bs_clf, np.nan_to_num(X[:, bs_sel]))

    def aud_p(X):
        return to_probs(aud_clf, X)

    # population defaults (asset contents)
    gnm_neu_mean, _ = pooled_neutral_stats(tr["gnm"], tr["y"], tr["act"])
    _, gnm_neu_std = pooled_neutral_stats(
        calibrate(tr["gnm"], tr["y"], tr["act"], 383), tr["y"], tr["act"])
    bs_neu_mean, _ = pooled_neutral_stats(tr["bs"], tr["y"], tr["act"])
    aud_neu_mean, aud_neu_std = pooled_neutral_stats(
        tr["aud"], tr["y"], tr["act"])

    def gnm_pop(X):
        x = X.copy()
        x[:, :383] -= gnm_neu_mean[:383]
        denom = np.sqrt(0.5 * gnm_neu_std ** 2 + 0.5 * gnm_glob ** 2) + 1e-9
        return x / denom * gnm_glob

    def bs_pop(X):
        x = X.copy()
        x[:, :52] -= bs_neu_mean[:52]
        return x

    def aud_pop(X, mean=aud_neu_mean, std=aud_neu_std):
        denom = np.sqrt(0.5 * std ** 2 + 0.5 * aud_glob ** 2) + 1e-9
        return (X - mean) / denom * aud_glob

    # ----- baseline: clip protocol, enrolled -----
    gnm_va = actor_scale(calibrate(va["gnm"], va["y"], va["act"], 383),
                         va["y"], va["act"])[0]
    bs_va = calibrate(va["bs"], va["y"], va["act"], 52)
    aud_va = audio_a2(va["aud"], va["y"], va["act"])[0]
    p_g, p_b, p_a = gnm_p(gnm_va), bs_p(bs_va), aud_p(aud_va)
    R["baseline_enrolled"] = {
        "gnm_face": acc(p_g, va["y"]), "bs_face": acc(p_b, va["y"]),
        "audio": acc(p_a, va["y"]),
        "gnm_fused": acc(fuse(p_g, p_a), va["y"]),
        "bs_fused": acc(fuse(p_b, p_a), va["y"]),
        "gnm_fused_pred": pred_dist(fuse(p_g, p_a)),
        "gnm_fused_per_class": per_class(fuse(p_g, p_a), va["y"]),
    }

    # ----- population default (unenrolled), clip features -----
    p_g0, p_b0, p_a0 = gnm_p(gnm_pop(va["gnm"])), bs_p(bs_pop(va["bs"])), \
        aud_p(aud_pop(va["aud"]))
    R["population_default_clip"] = {
        "gnm_face": acc(p_g0, va["y"]), "bs_face": acc(p_b0, va["y"]),
        "audio": acc(p_a0, va["y"]),
        "gnm_fused": acc(fuse(p_g0, p_a0), va["y"]),
        "bs_fused": acc(fuse(p_b0, p_a0), va["y"]),
        "gnm_face_pred": pred_dist(p_g0), "bs_face_pred": pred_dist(p_b0),
        "audio_pred": pred_dist(p_a0),
        "gnm_fused_pred": pred_dist(fuse(p_g0, p_a0)),
        "gnm_fused_per_class": per_class(fuse(p_g0, p_a0), va["y"]),
        "bs_fused_per_class": per_class(fuse(p_b0, p_a0), va["y"]),
    }

    # ----- GNM window / fps (per-frame sequences, enrolled cal) -----
    # extracted at every 2nd video frame (~15 fps); live GNM ~7.8 fps
    # trailing 3 s ~= stride 2 over the clip (clip < 3 s), decision
    # mid-utterance ~= trailing 1.5 s / 2 s windows.
    seqs = []
    for m in va_meta:
        s = np.load(root / "phase2" / "glr_solved" /
                    (pathlib.Path(m["file"]).stem + ".npz"))["cold"]
        seqs.append(s.astype(np.float64))
    R["clip_frames_extracted"] = {
        "mean": float(np.mean([len(s) for s in seqs])),
        "median": float(np.median([len(s) for s in seqs]))}

    def gnm_feat(seqs_, pick):
        rows = []
        for s in seqs_:
            w = pick(s)
            rows.append(np.concatenate([w.mean(0), np.abs(w).max(0)]))
        return np.array(rows)

    variants = {
        "whole_clip_15fps": lambda s: s,
        "whole_clip_stride2_7.5fps": lambda s: s[::2],
        "trailing_2s_stride2": lambda s: s[-30::2],
        "trailing_1.5s_stride2": lambda s: s[-22::2],
        "trailing_1s_stride2": lambda s: s[-15::2],
        "first_1.5s_stride2": lambda s: s[:22:2],
    }
    R["gnm_window_enrolled"] = {}
    for name, pick in variants.items():
        X = gnm_feat(seqs, pick)
        # calibration mean/std still from whole-clip neutral enrollment
        Xc = calibrate(X, va["y"], va["act"], 383)
        # actor_scale std from whole-clip neutral (as enrolled app std
        # would be from its own subwindows; see next block)
        Xs = actor_scale(Xc, va["y"], va["act"])[0]
        p = gnm_p(Xs)
        R["gnm_window_enrolled"][name] = {
            "face": acc(p, va["y"]), "pred": pred_dist(p),
            "per_class": per_class(p, va["y"])}
    # peak inflation/deflation magnitude: |peak| mean ratio vs clip
    base_peak = np.abs(gnm_feat(seqs, lambda s: s)[:, 383:]).mean()
    R["gnm_peak_mean_ratio"] = {
        name: float(np.abs(gnm_feat(seqs, pick)[:, 383:]).mean()
                    / base_peak)
        for name, pick in variants.items()}

    # enrollment std from 1 s subwindows of neutral clips (app protocol:
    # 1 s groups, clip-level mean+|peak| rows, std across rows), live
    # feature whole-clip stride2; mean from same subwindows.
    neu_by_actor = {}
    for s, m in zip(seqs, va_meta):
        if m["emotion"] == "NEUTRAL":
            neu_by_actor.setdefault(m["actor"], []).append(s[::2])
    X_live = gnm_feat(seqs, lambda s: s[::2])
    X_enr = X_live.copy()
    for a, clips in neu_by_actor.items():
        rows = []
        for s in clips:  # ~7-8 frames per 1 s at 7.8 fps
            for i in range(0, len(s) - 2, 8):
                w = s[i:i + 8]
                if len(w) >= 3:
                    rows.append(np.concatenate(
                        [w.mean(0), np.abs(w).max(0)]))
        rows = np.array(rows)
        mean, std = rows.mean(0), rows.std(0)
        idx = va["act"] == a
        x = X_live[idx].copy()
        x[:, :383] -= mean[:383]
        denom = np.sqrt(0.5 * std ** 2 + 0.5 * gnm_glob ** 2) + 1e-9
        X_enr[idx] = x / denom * gnm_glob
    p = gnm_p(X_enr)
    R["gnm_live_enroll_1s_subwindow"] = {
        "face": acc(p, va["y"]), "pred": pred_dist(p),
        "per_class": per_class(p, va["y"])}

    # ----- audio: app streaming estimator -----
    import librosa
    app_clip, app_pad_front, app_pad_back = [], [], []
    enroll_rows = {}  # actor -> 1 s subwindow app features (neutral)
    for m in va_meta:
        wav = root / "crema-d" / "AudioWAV" / \
            (pathlib.Path(m["file"]).stem + ".wav")
        y, _ = librosa.load(str(wav), sr=SR)
        fr = app_frames(y)
        app_clip.append(app_window_features(fr))
        # 4 s trailing window: utterance at end (silence before) and
        # utterance then silence (decision after speech ended)
        need = int(4.0 * SR) - len(y)
        if need > 0:
            sil = np.zeros(need)
            app_pad_front.append(app_window_features(
                app_frames(np.concatenate([sil, y]))))
            app_pad_back.append(app_window_features(
                app_frames(np.concatenate([y, sil]))))
        else:
            app_pad_front.append(app_clip[-1])
            app_pad_back.append(app_clip[-1])
        if m["emotion"] == "NEUTRAL":
            rows = []
            for i in range(0, len(fr["voiced"]) - 7, 31):  # 1 s groups
                f = app_window_features(slice_frames(fr, slice(i, i + 31)))
                if f is not None:
                    rows.append(f)
            enroll_rows.setdefault(m["actor"], []).extend(rows)
    app_clip = np.array(app_clip)
    app_pad_front = np.array(app_pad_front)
    app_pad_back = np.array(app_pad_back)
    np.savez(pathlib.Path(args.out).with_suffix(".npz"),
             app_clip=app_clip, app_pad_front=app_pad_front,
             app_pad_back=app_pad_back, harness=va["aud"], y=va["y"])

    # feature shift per dim (val): harness vs app clip / padded
    names = (["logf0_med", "logf0_std", "f0_ratio", "logrms_m", "logrms_s",
              "logrms_r", "cent_m", "cent_s", "cent_r", "roll_m", "roll_s",
              "roll_r", "zcr_m", "zcr_s", "zcr_r"]
             + [f"mfcc{c}_m" for c in range(1, 13)]
             + [f"mfcc{c}_s" for c in range(1, 5)]
             + ["duration", "voiced_ratio"])
    R["audio_feature_shift"] = {
        names[i]: {
            "harness_mean": float(va["aud"][:, i].mean()),
            "app_clip_mean": float(app_clip[:, i].mean()),
            "app_pad4s_mean": float(app_pad_front[:, i].mean()),
            "train_glob_std": float(aud_glob[i]),
            "shift_clip_in_glob_std": float(
                (app_clip[:, i].mean() - va["aud"][:, i].mean())
                / aud_glob[i]),
        } for i in range(33)}

    def aud_variant(X, cal):
        if cal == "enrolled_harness":  # per-actor neutral, app features
            out = X.copy()
            for a in sorted(set(va["act"])):
                neu = (va["act"] == a) & (va["y"] == "NEUTRAL")
                for i in np.where(va["act"] == a)[0]:
                    others = np.where(neu)[0]
                    others = others[others != i]
                    mu = X[others].mean(0)
                    sd = np.sqrt(0.5 * X[others].std(0) ** 2
                                 + 0.5 * aud_glob ** 2) + 1e-9
                    out[i] = (X[i] - mu) / sd * aud_glob
            return aud_p(out)
        if cal == "enroll_1s_app":  # app Calibrate: 1 s subwindow stats
            out = X.copy()
            for a in sorted(set(va["act"])):
                rows = np.array(enroll_rows[a])
                mu, sd0 = rows.mean(0), rows.std(0)
                sd = np.sqrt(0.5 * sd0 ** 2 + 0.5 * aud_glob ** 2) + 1e-9
                idx = va["act"] == a
                out[idx] = (X[idx] - mu) / sd * aud_glob
            return aud_p(out)
        return aud_p(aud_pop(X))  # population default

    R["audio_live"] = {}
    for feat_name, X in [("app_clip", app_clip),
                         ("app_pad4s_front", app_pad_front),
                         ("app_pad4s_back", app_pad_back)]:
        for cal in ["enrolled_harness", "enroll_1s_app", "population"]:
            p = aud_variant(X, cal)
            R["audio_live"][f"{feat_name}+{cal}"] = {
                "audio": acc(p, va["y"]), "pred": pred_dist(p),
                "per_class": per_class(p, va["y"])}

    # silence / room tone: what the ungated fusion hears with no speech
    rng = np.random.default_rng(0)
    sil_feats = []
    for level in [0.0, 1e-4, 3e-4, 1e-3]:
        y = rng.normal(0, level, 4 * SR) if level else np.zeros(4 * SR)
        sil_feats.append(app_window_features(app_frames(y)))
    sil_feats = np.array(sil_feats)
    p_sil_pop = aud_p(aud_pop(sil_feats))
    R["silence_audio"] = {
        "levels_rms": [0.0, 1e-4, 3e-4, 1e-3],
        "features": sil_feats.tolist(),
        "probs_population": p_sil_pop.tolist(),
    }
    # neutral face (val NEUTRAL clips, enrolled) fused with silence audio
    neu = va["y"] == "NEUTRAL"
    for j, level in enumerate([0.0, 1e-4, 3e-4, 1e-3]):
        pf = fuse(p_g[neu], np.tile(p_sil_pop[j], (neu.sum(), 1)))
        R["silence_audio"][f"neutral_face_fused_rms{level}"] = pred_dist(pf)
    # face-only neutral pred for reference
    R["silence_audio"]["neutral_face_only_gnm"] = pred_dist(p_g[neu])
    R["silence_audio"]["neutral_face_only_bs"] = pred_dist(p_b[neu])

    # ----- combined live protocol (best-case enrolled, worst-case) -----
    p_a_live_enr = aud_variant(app_pad_front, "enroll_1s_app")
    p_a_live_pop = aud_variant(app_pad_front, "population")
    p_g_live = gnm_p(X_enr)
    R["combined_live"] = {
        "gnm_enrolled_app_audio_pad4s": {
            "fused": acc(fuse(p_g_live, p_a_live_enr), va["y"]),
            "pred": pred_dist(fuse(p_g_live, p_a_live_enr)),
            "per_class": per_class(fuse(p_g_live, p_a_live_enr), va["y"])},
        "gnm_population_app_audio_pad4s_pop": {
            "fused": acc(fuse(p_g0, p_a_live_pop), va["y"]),
            "pred": pred_dist(fuse(p_g0, p_a_live_pop)),
            "per_class": per_class(fuse(p_g0, p_a_live_pop), va["y"])},
        "bs_population_app_audio_pad4s_pop": {
            "fused": acc(fuse(p_b0, p_a_live_pop), va["y"]),
            "pred": pred_dist(fuse(p_b0, p_a_live_pop)),
            "per_class": per_class(fuse(p_b0, p_a_live_pop), va["y"])},
        "face_only_gnm_live_enrolled": acc(p_g_live, va["y"]),
        "face_only_bs_population": acc(p_b0, va["y"]),
    }

    pathlib.Path(args.out).write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items()
                      if k != "audio_feature_shift"}, indent=1))


if __name__ == "__main__":
    main()
