#!/usr/bin/env python3
"""Face live-protocol factors on val actors 1081-1091 (diagnostic):
- MediaPipe blendshape peak at live ~30 fps (every frame) vs harness
  every-2nd-frame (~15 fps), whole clip and trailing windows.
- GNM solver warm-start (app: cold 4 iters then warm 2) vs harness
  cold 4 iters every frame, on stored GLR landmark sequences.
- GLR preprocessing: app squashes the whole camera frame to 448x448;
  harness center-crops a square then resizes. Re-run GLR on val clips
  with squash preprocessing and compare coefficients/accuracy.
Models: shipped phase-2 config retrained on 1001-1080 (as export).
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

from export_phase2_models import (  # noqa: E402
    actor_scale, calibrate, load_pools, to_probs, train_hgb)
from live_bias_eval import acc, per_class, pred_dist  # noqa: E402


def _mp_one(args):
    root, name = args
    os.nice(10)
    os.environ.setdefault(
        "LD_LIBRARY_PATH",
        str(pathlib.Path(root) / "egl-libs/usr/lib/x86_64-linux-gnu"))
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(pathlib.Path(root) /
                                 "data/face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True)
    lm = vision.FaceLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(str(pathlib.Path(root) / "crema-d/VideoFlash"
                               / name))
    bs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        bs.append([c.score for c in r.face_blendshapes[0]]
                  if r.face_blendshapes else [np.nan] * 52)
    cap.release()
    return name, np.array(bs, dtype=np.float32)


def _glr_squash_one(args):
    root, names = args
    os.nice(10)
    import cv2
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(pathlib.Path(root) /
                                    "glr/model_fp16.tflite"),
                     num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    outs = [d["index"] for d in it.get_output_details()]
    out = {}
    for name in names:
        cap = cv2.VideoCapture(str(pathlib.Path(root) /
                                   "crema-d/VideoFlash" / name))
        lms, vs, idx = [], [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            idx += 1
            if idx % 2:
                continue
            img = cv2.cvtColor(cv2.resize(f, (448, 448)),
                               cv2.COLOR_BGR2RGB)
            it.set_tensor(inp, img[None])
            it.invoke()
            lms.append(it.get_tensor(outs[0])[0])
            vs.append(it.get_tensor(outs[1])[0])
        cap.release()
        out[name] = (np.array(lms, dtype=np.float32),
                     np.array(vs, dtype=np.float32))
    return out

_SOLVER = None


def _solver_init():
    os.nice(10)
    global _SOLVER
    from batch_solver import BatchSolver
    _SOLVER = BatchSolver()


def _solve_one(args):
    root, name = args
    z = np.load(pathlib.Path(root) / "phase2" / "glr_sequence" /
                (pathlib.Path(name).stem + ".npz"))
    cold, _ = _SOLVER.solve_batch(z["lm"], z["var"], iters=4, warm=False)
    warm, _ = _SOLVER.solve_batch(z["lm"], z["var"], iters=2, warm=True)
    return cold, warm


def _solve_squash_one(lm_var):
    lm, var = lm_var
    cold, _ = _SOLVER.solve_batch(lm, var, iters=4, warm=False)
    return cold


def feat_bs(seqs, pick):
    rows = []
    for s in seqs:
        w = pick(s)
        w = w[~np.isnan(w[:, 0])]
        if len(w) == 0:
            rows.append(np.full(104, np.nan))
        else:
            rows.append(np.concatenate([w.mean(0), w.max(0)]))
    return np.array(rows)


def feat_gnm(seqs, pick=lambda s: s):
    return np.array([np.concatenate([pick(s).mean(0),
                                     np.abs(pick(s)).max(0)])
                     for s in seqs])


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
    names = [m["file"] for m in va_meta]
    R = {}

    bs_tr = calibrate(tr["bs"], tr["y"], tr["act"], 52)
    ok = ~np.isnan(bs_tr[:, 0])
    bs_clf, bs_sel = train_hgb(bs_tr[ok], tr["y"][ok])
    gnm_tr = actor_scale(calibrate(tr["gnm"], tr["y"], tr["act"], 383),
                         tr["y"], tr["act"])[0]
    gnm_clf, gnm_sel = train_hgb(gnm_tr, tr["y"])

    def bs_eval(X, label):
        Xc = calibrate(X, va["y"], va["act"], 52)
        p = to_probs(bs_clf, np.nan_to_num(Xc[:, bs_sel]))
        R[label] = {"face_enrolled": acc(p, va["y"]),
                    "pred": pred_dist(p),
                    "per_class": per_class(p, va["y"])}
        return p

    def gnm_eval(X, label):
        Xc = calibrate(X, va["y"], va["act"], 383)
        Xs = actor_scale(Xc, va["y"], va["act"])[0]
        p = to_probs(gnm_clf, np.nan_to_num(Xs[:, gnm_sel]))
        R[label] = {"face_enrolled": acc(p, va["y"]),
                    "pred": pred_dist(p),
                    "per_class": per_class(p, va["y"])}
        return p

    # --- MediaPipe per-frame sequences (val) ---
    cache = root / "live_bias_mp_seq_val.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        seqs = list(z["seqs"])
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(8) as pool:
            res = dict(pool.map(_mp_one, [(str(root), n) for n in names],
                                chunksize=16))
        seqs = [res[n] for n in names]
        np.savez(cache, seqs=np.array(seqs, dtype=object))
    R["mp_frames_per_clip"] = float(np.mean([len(s) for s in seqs]))
    # video fps: frames / clip seconds; extracted harness = every 2nd.
    variants = {
        "bs_harness_every2nd": lambda s: s[1::2],
        "bs_live_every_frame_30fps": lambda s: s,
        "bs_live_trailing3s_30fps": lambda s: s[-90:],
        "bs_live_trailing3s_thinned15fps": lambda s: s[-90::2],
        "bs_live_trailing1.5s_30fps": lambda s: s[-45:],
    }
    base_peak = None
    for label, pick in variants.items():
        X = feat_bs(seqs, pick)
        if base_peak is None:
            base_peak = np.nanmean(X[:, 52:])
        R[label + "_peak_mean_ratio"] = float(
            np.nanmean(X[:, 52:]) / base_peak)
        bs_eval(X, label)

    # --- GNM warm solver on stored landmark sequences ---
    from multiprocessing import get_context
    with get_context("spawn").Pool(8, initializer=_solver_init) as pool:
        solved = pool.map(_solve_one,
                          [(str(root), n) for n in names], chunksize=16)
    cold_seqs = [c for c, _ in solved]
    warm_seqs = [w for _, w in solved]
    print("solver done", flush=True)
    R["gnm_warm_coef_rms_ratio"] = float(
        np.sqrt(np.mean(np.concatenate(
            [w.ravel() for w in warm_seqs]) ** 2)) /
        np.sqrt(np.mean(np.concatenate(
            [c.ravel() for c in cold_seqs]) ** 2)))
    gnm_eval(feat_gnm(cold_seqs), "gnm_cold4_harness")
    gnm_eval(feat_gnm(warm_seqs), "gnm_warm2_app")
    gnm_eval(feat_gnm(warm_seqs, lambda s: s[::2]),
             "gnm_warm2_stride2_livefps")

    # --- GLR squash preprocessing ---
    cache2 = root / "live_bias_glr_squash_val.npz"
    if cache2.exists():
        z = np.load(cache2, allow_pickle=True)
        squash = z["data"].item()
    else:
        from multiprocessing import get_context
        chunks = [names[i::8] for i in range(8)]
        with get_context("spawn").Pool(8) as pool:
            parts = pool.map(_glr_squash_one,
                             [(str(root), c) for c in chunks])
        squash = {}
        for p in parts:
            squash.update(p)
        np.savez(cache2, data=np.array([squash], dtype=object))
    with get_context("spawn").Pool(8, initializer=_solver_init) as pool:
        sq_seqs = pool.map(_solve_squash_one,
                           [squash[n] for n in names], chunksize=16)
    print("squash solve done", flush=True)
    R["gnm_squash_coef_rms_ratio"] = float(
        np.sqrt(np.mean(np.concatenate(
            [s.ravel() for s in sq_seqs]) ** 2)) /
        np.sqrt(np.mean(np.concatenate(
            [c.ravel() for c in cold_seqs]) ** 2)))
    gnm_eval(feat_gnm(sq_seqs), "gnm_squash_preprocess_app")
    gnm_eval(feat_gnm(sq_seqs, lambda s: s[::2]),
             "gnm_squash_stride2")

    pathlib.Path(args.out).write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(k, v if not isinstance(v, dict) else
              (round(v["face_enrolled"], 4), v["pred"]))


if __name__ == "__main__":
    main()
