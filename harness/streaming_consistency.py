#!/usr/bin/env python3
"""Streaming vs whole-clip consistency + sensory baseline (T3).

Same clips, same models, two protocols:

* whole-clip: face mean+|peak| over all extracted frames, audio
  app-estimator segment (trailing 2.5 s ending at last voiced frame)
  over the full clip -- the protocol behind the reported clip numbers.
* streaming: decisions every 250 ms from 0.25 s to clip end, face
  trailing 3 s window subsampled to ~7.5 fps (live GNM rate), audio
  trailing 2.5 s voiced segment ending at the last voiced frame at or
  before the decision time, speech gate (last voiced <= 1.2 s ago,
  >= 20 voiced frames in segment, voiced ratio >= 0.2; else face-only
  fusion), log-linear fusion w=0.5. This mirrors the shipped v2 live
  protocol (results/live-bias/) as closely as derived data allows.

Models are the shipped phase-2 config family (GNM HGB top-200 variance
+ audio logreg on the app estimator, dual enrolled/population
calibration), retrained on the actors available in the local harness
tree. The full phase2/ asset tree (train 1001-1080 / val 1081-1091)
lives on pop-os; a VM harness tree only holds GNM sequences for
actors 1001-1020, so defaults train on 1001-1015 and evaluate on the
actor-disjoint 1016-1020. Numbers are therefore a protocol-delta
measurement at smaller scale, NOT a reproduction of the 76.1/75.1
val figures and not a clean >=80 claim of any kind.

Known non-coverage vs the live app: blendshape path (no per-frame
blendshape sequences in the harness tree, aggregate only), MediaPipe
LIVE_STREAM smoothing, camera framing / GLR crop, mic gain/AGC,
spontaneous speech, enrollment from continuous speech (enrolled stats
here come from the eval actor's neutral clips, leave-one-out), and
decision-time compute latency. CREMA-D acted clips are ~2-3 s, so
cold-start dominates every segment; steady-state behaviour on long
neutral spans is extrapolated, not measured.

Usage (from harness/):  python streaming_consistency.py \
    [--harness ../../mimic-harness] [--out results.json]
Aggregate metrics only; CREMA-D derived results carry ODbL/DbCL
attribution in the results README.
"""
import argparse
import csv
import json
import math
import os
import pathlib
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from app_audio_features import (  # noqa: E402
    FRAME, SEG_FRAMES, SR, app_frames, app_window_features, slice_frames)
from export_phase2_models import (  # noqa: E402
    LABELS, actor_scale, audio_a2, calibrate, pooled_neutral_stats,
    to_probs, train_hgb)
from sensory_metrics import sensory_summary  # noqa: E402

EMO = {"ANG": "ANGRY", "DIS": "DISGUST", "FEA": "FEAR",
       "HAP": "HAPPY", "NEU": "NEUTRAL", "SAD": "SAD"}
SEQ_DIRS = ["cremad_glr_solved", "cremad_v2_glr_solved",
            "cremad_val_glr_solved", "phase2/glr_solved"]
SEQ_FPS = 15.0          # extracted every 2nd video frame
STRIDE_S = 0.25
FACE_WINDOW_S = 3.0
FACE_SUBSAMPLE = 2      # 15 -> 7.5 fps, live GNM rate


def discover(root):
    """{stem: seq_path} for every GNM sequence in the harness tree."""
    found = {}
    for d in SEQ_DIRS:
        p = root / d
        if p.is_dir():
            for f in p.glob("*.npz"):
                found.setdefault(f.stem, f)
    return found


def parse(stem):
    actor, _sent, emo, _inten = stem.split("_")
    return int(actor), EMO[emo]


def face_feat(seq):
    return np.concatenate([seq.mean(0), np.abs(seq).max(0)])


def fuse(pf, pa):
    s = 0.5 * np.log(np.maximum(pf, 1e-6)) + \
        0.5 * np.log(np.maximum(pa, 1e-6))
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


class Calibrator:
    """Enrolled (per-actor neutral, leave-one-clip-out) and population
    transforms for one modality, mirroring export_phase2_models /
    live_bias_eval exactly."""

    def __init__(self, train_x, train_y, train_act, level=None):
        self.level = level  # face: only first `level` dims get mean sub
        self.glob = np.nanstd(train_x, 0) + 1e-9
        self.neu_mean, self.neu_std = pooled_neutral_stats(
            train_x, train_y, train_act)
        if level is not None:  # GNM: std pooled on calibrated features
            cal = calibrate(train_x, train_y, train_act, level)
            _, self.neu_std = pooled_neutral_stats(cal, train_y, train_act)
            _, self.glob = actor_scale(cal, train_y, train_act)

    def population(self, X):
        x = X.copy()
        if self.level is not None:
            x[:, :self.level] -= self.neu_mean[:self.level]
        else:
            x = x - self.neu_mean
        denom = np.sqrt(0.5 * self.neu_std ** 2
                        + 0.5 * self.glob ** 2) + 1e-9
        return x / denom * self.glob

    def enrolled(self, X, act, clip_ids, ref_x, ref_y, ref_act, ref_ids):
        """ref_* are whole-clip features of the eval pool (neutral rows
        form each actor's enrollment); a row never enrolls on its own
        clip. Audio (level None) also subtracts the full mean."""
        out = X.copy()
        for a in sorted(set(act)):
            neu = np.where((ref_act == a) & (ref_y == "NEUTRAL"))[0]
            for i in np.where(act == a)[0]:
                others = neu[ref_ids[neu] != clip_ids[i]]
                if len(others) == 0:
                    others = neu
                mu = np.nanmean(ref_x[others], 0)
                sd = np.sqrt(0.5 * np.nanstd(ref_x[others], 0) ** 2
                             + 0.5 * self.glob ** 2) + 1e-9
                if self.level is not None:
                    out[i, :self.level] = X[i, :self.level] - mu[:self.level]
                    out[i] = out[i] / sd * self.glob
                else:
                    out[i] = (X[i] - mu) / sd * self.glob
        return out


def audio_segment(fr, upto_frame=None):
    """(features, gate_ok) for the live segment protocol at a decision
    time; upto_frame=None means whole clip (gate not applied)."""
    voiced = np.where(fr["voiced"])[0]
    if upto_frame is not None:
        voiced = voiced[voiced <= upto_frame]
    if len(voiced) == 0:
        end = len(fr["voiced"]) - 1 if upto_frame is None else upto_frame
        start = max(0, end - SEG_FRAMES + 1)
        feats = app_window_features(slice_frames(fr, slice(start, end + 1)))
        return (feats if feats is not None else np.zeros(33)), False
    end = int(voiced[-1])
    start = max(0, end - SEG_FRAMES + 1)
    seg = slice_frames(fr, slice(start, end + 1))
    n_voiced = int(seg["voiced"].sum())
    gate = True
    if upto_frame is not None:
        gate = ((upto_frame - end) * FRAME / SR <= 1.2
                and n_voiced >= 20
                and seg["voiced"].mean() >= 0.2)
    feats = app_window_features(seg)
    if feats is None:  # <8 frames: no audio estimate possible
        return np.zeros(33), False
    return feats, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness",
                    default=os.environ.get(
                        "MIMIC_HARNESS",
                        str(pathlib.Path(__file__).resolve().parent
                            / ".." / ".." / "mimic-harness")))
    ap.add_argument("--train-actors", default="1001-1015")
    ap.add_argument("--eval-actors", default="1016-1020")
    ap.add_argument("--out", default="streaming_consistency.json")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    root = pathlib.Path(args.harness)

    def actor_range(s):
        lo, hi = s.split("-")
        return set(range(int(lo), int(hi) + 1))

    train_actors, eval_actors = actor_range(args.train_actors), \
        actor_range(args.eval_actors)
    seqs = discover(root)
    clips = []
    for stem, path in sorted(seqs.items()):
        actor, emo = parse(stem)
        if actor in train_actors | eval_actors:
            clips.append({"stem": stem, "actor": actor, "y": emo,
                          "seq_path": path,
                          "split": "train" if actor in train_actors
                          else "eval"})
    tr = [c for c in clips if c["split"] == "train"]
    ev = [c for c in clips if c["split"] == "eval"]
    print(f"clips train={len(tr)} eval={len(ev)} "
          f"actors train={sorted({c['actor'] for c in tr})} "
          f"eval={sorted({c['actor'] for c in ev})}")
    assert tr and ev

    import librosa
    import pickle
    cache_path = root / "streaming_consistency_cache.pkl"
    cache = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}
    dirty = False
    for c in clips:
        c["seq"] = np.load(c["seq_path"])["cold"].astype(np.float64)
        c["duration"] = len(c["seq"]) / SEQ_FPS
        if c["stem"] in cache:
            c["frames"] = cache[c["stem"]]
        else:
            wav = root / "crema-d" / "AudioWAV" / (c["stem"] + ".wav")
            y, _ = librosa.load(str(wav), sr=SR)
            c["frames"] = app_frames(y)
            cache[c["stem"]] = c["frames"]
            dirty = True
        c["face_whole"] = face_feat(c["seq"])
        c["aud_whole"], _ = audio_segment(c["frames"])
    if dirty:  # local derived-data cache, never committed
        pickle.dump(cache, open(cache_path, "wb"))

    def stack(pool, key):
        return np.array([c[key] for c in pool])

    tr_y = np.array([c["y"] for c in tr]); tr_act = np.array([c["actor"] for c in tr])
    ev_y = np.array([c["y"] for c in ev]); ev_act = np.array([c["actor"] for c in ev])
    ev_ids = np.array([c["stem"] for c in ev])

    face_cal = Calibrator(stack(tr, "face_whole"), tr_y, tr_act, level=383)
    aud_cal = Calibrator(stack(tr, "aud_whole"), tr_y, tr_act)

    # Train dual models exactly as the v2 export family.
    models = {}
    gnm_tr_enr = actor_scale(
        calibrate(stack(tr, "face_whole"), tr_y, tr_act, 383),
        tr_y, tr_act)[0]
    aud_tr_enr = audio_a2(stack(tr, "aud_whole"), tr_y, tr_act)[0]
    for state, fx, ax in [
            ("enrolled", gnm_tr_enr, aud_tr_enr),
            ("population", face_cal.population(stack(tr, "face_whole")),
             aud_cal.population(stack(tr, "aud_whole")))]:
        face_clf, sel = train_hgb(fx, tr_y)
        aud_clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=0.5))
        aud_clf.fit(ax, tr_y)
        models[state] = (face_clf, sel, aud_clf)

    def probs(state, face_x, aud_x, act, ids, gate=None):
        face_clf, sel, aud_clf = models[state]
        if state == "enrolled":
            fx = face_cal.enrolled(face_x, act, ids, stack(ev, "face_whole"),
                                   ev_y, ev_act, ev_ids)
            ax = aud_cal.enrolled(aud_x, act, ids, stack(ev, "aud_whole"),
                                  ev_y, ev_act, ev_ids)
        else:
            fx, ax = face_cal.population(face_x), aud_cal.population(aud_x)
        pf = to_probs(face_clf, np.nan_to_num(fx[:, sel]))
        pa = to_probs(aud_clf, ax)
        fused = fuse(pf, pa)
        if gate is not None:  # speech gate failed -> face-only
            fused = np.where(np.asarray(gate)[:, None], fused, pf)
        return pf, pa, fused

    results = {"train_actors": sorted(train_actors),
               "eval_actors": sorted(eval_actors),
               "n_train": len(tr), "n_eval": len(ev), "states": {}}
    rng = np.random.default_rng(20261226)

    for state in ["enrolled", "population"]:
        # --- whole-clip protocol ---
        pf, pa, fused = probs(state, stack(ev, "face_whole"),
                              stack(ev, "aud_whole"), ev_act, ev_ids)
        whole = {}
        for name, p in [("face", pf), ("audio", pa), ("fused", fused)]:
            pred = np.array(LABELS)[p.argmax(1)]
            k = int((pred == ev_y).sum())
            whole[name] = {"accuracy": k / len(ev), "k": k, "n": len(ev),
                           "wilson95": wilson(k, len(ev))}
        whole_segs = [{"true_label": c["y"], "t_start": 0.0,
                       "t_end": c["duration"],
                       "steps": [{"t": c["duration"],
                                  "pred_label": LABELS[int(fused[i].argmax())],
                                  "probs": dict(zip(LABELS, fused[i]))}]}
                      for i, c in enumerate(ev)]
        whole["sensory_single_step"] = sensory_summary(whole_segs)

        # --- streaming protocol, per stride ---
        seg_rows = []   # (clip_idx, t, face_x, aud_x, gate)
        for i, c in enumerate(ev):
            t = STRIDE_S
            while t <= c["duration"] + 1e-9:
                n_end = min(len(c["seq"]), int(t * SEQ_FPS))
                n_win = int(FACE_WINDOW_S * SEQ_FPS)
                window = c["seq"][max(0, n_end - n_win):n_end:FACE_SUBSAMPLE]
                if len(window) == 0:
                    window = c["seq"][:1]
                aud_x, gate = audio_segment(
                    c["frames"], upto_frame=int(t * SR / FRAME))
                seg_rows.append((i, t, face_feat(window), aud_x, gate))
                t += STRIDE_S
        idx = np.array([r[0] for r in seg_rows])
        _, _, p_stream = probs(
            state, np.array([r[2] for r in seg_rows]),
            np.array([r[3] for r in seg_rows]), ev_act[idx], ev_ids[idx],
            gate=[r[4] for r in seg_rows])
        segments = [{"true_label": c["y"], "t_start": 0.0,
                     "t_end": c["duration"], "steps": []} for c in ev]
        for (i, t, *_), p in zip(seg_rows, p_stream):
            segments[i]["steps"].append(
                {"t": t, "pred_label": LABELS[int(p.argmax())],
                 "probs": dict(zip(LABELS, (float(v) for v in p)))})
        final_pred = np.array([s["steps"][-1]["pred_label"]
                               for s in segments])
        k_final = int((final_pred == ev_y).sum())
        stream = {
            "final_stride_accuracy": k_final / len(ev),
            "final_stride_wilson95": wilson(k_final, len(ev)),
            "step_accuracy": float(np.mean(
                [s["pred_label"] == seg["true_label"]
                 for seg in segments for s in seg["steps"]])),
            "n_steps": int(sum(len(s["steps"]) for s in segments)),
            "gate_open_fraction": float(np.mean([r[4] for r in seg_rows])),
            "sensory": sensory_summary(segments),
        }
        # Clip-resample bootstrap CIs for the sensory metrics.
        keys = ["neutral_far_events_per_min", "label_switches_per_min",
                "ttc_median_s", "ttc_censored_fraction", "ece"]
        boot = {k: [] for k in keys}
        for _ in range(1000):
            sample = [segments[i] for i in
                      rng.integers(0, len(segments), len(segments))]
            s = sensory_summary(sample)
            for k in keys:
                if s[k] is not None:
                    boot[k].append(s[k])
        stream["sensory_bootstrap95"] = {
            k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in boot.items() if v}
        results["states"][state] = {"whole_clip": whole, "streaming": stream}
        print(state, "whole fused", round(whole["fused"]["accuracy"], 4),
              "stream final", round(stream["final_stride_accuracy"], 4),
              "step", round(stream["step_accuracy"], 4),
              {k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in stream["sensory"].items()})

    pathlib.Path(args.out).write_text(json.dumps(results, indent=1))
    print("saved", args.out)
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["state", "protocol", "metric", "value",
                        "ci_lo", "ci_hi", "n", "note"])
            for state, r in results["states"].items():
                for name in ["face", "audio", "fused"]:
                    m = r["whole_clip"][name]
                    w.writerow([state, "whole_clip", f"{name}_accuracy",
                                round(m["accuracy"], 4),
                                round(m["wilson95"][0], 4),
                                round(m["wilson95"][1], 4), m["n"],
                                "Wilson 95% CI"])
                s = r["streaming"]
                w.writerow([state, "streaming", "fused_final_stride_accuracy",
                            round(s["final_stride_accuracy"], 4),
                            round(s["final_stride_wilson95"][0], 4),
                            round(s["final_stride_wilson95"][1], 4),
                            results["n_eval"], "Wilson 95% CI"])
                w.writerow([state, "streaming", "fused_step_accuracy",
                            round(s["step_accuracy"], 4), "", "",
                            s["n_steps"], "steps correlated within clip"])
                for k, v in s["sensory"].items():
                    ci = s["sensory_bootstrap95"].get(k, ["", ""])
                    w.writerow([state, "streaming", k,
                                round(v, 4) if isinstance(v, float) else v,
                                round(ci[0], 4) if ci[0] != "" else "",
                                round(ci[1], 4) if ci[1] != "" else "",
                                results["n_eval"],
                                "clip-bootstrap 95% CI" if ci[0] != "" else ""])
                w.writerow([state, "whole_clip", "ece",
                            round(r["whole_clip"]["sensory_single_step"]["ece"], 4),
                            "", "", results["n_eval"], "single-step ECE"])
        print("saved", args.csv)


if __name__ == "__main__":
    main()
