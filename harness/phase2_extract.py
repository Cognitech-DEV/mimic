#!/usr/bin/env python3
"""Phase 2 pair 1A: full CREMA-D feature extraction into phase2/.

Protocol identical to pair4_extract.py / extract_cremad_v2.py:
- every 2nd frame (keep even frame indices, 1-based)
- GLR: center square crop -> 448x448 RGB, glr/model_fp16.tflite,
  1 thread/worker; lm (729,2) + var saved per clip
- solver: BatchSolver.solve_batch(iters=4), cold (frames,383)
- MediaPipe: full frame, blendshape mean/peak/std + pose/gaze aggregates
- audio: identical feature fn to extract_cremad_audio.py (33 dims)

Split (frozen 2026-12-24): train pool actors 1001-1080, validation
actors 1081-1091 (extraction only; no training/tuning on validation).
Existing identical-protocol outputs for actors 1001-1020 are hardlinked
into phase2/ instead of recomputed. Checkpointed per clip; rerun resumes.
Workers run nice(10): pop-os is a CI runner first.
"""
import json
import os
import pathlib
import time

# 8 workers x BLAS threads thrashes (load >80 observed 2026-12-24);
# pin BLAS to 1 thread/worker before numpy loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "phase2"
EMO = {"ANG": "ANGRY", "DIS": "DISGUST", "FEA": "FEAR",
       "HAP": "HAPPY", "NEU": "NEUTRAL", "SAD": "SAD"}
VAL = set(range(1081, 1092))
GLR_WORKERS = 8
MP_WORKERS = 8
SOLVE_WORKERS = 8
AUDIO_WORKERS = 8


def meta_all():
    clips = sorted(p.name for p in (ROOT / "crema-d/VideoFlash").glob("*.flv"))
    return [{"file": c, "actor": int(c.split("_")[0]),
             "emotion": EMO[c.split("_")[2]],
             "intensity": c.split("_")[3].split(".")[0],
             "split": "val" if int(c.split("_")[0]) in VAL else "train"}
            for c in clips]


def seed_existing(meta):
    """Hardlink prior identical-protocol outputs (actors 1001-1020)."""
    seeded = {"glr_sequence": 0, "glr_solved": 0, "mp": 0}
    sources = {
        "glr_sequence": ["cremad_glr_sequence", "cremad_v2_glr_sequence",
                         "cremad_val_glr_sequence"],
        "glr_solved": ["cremad_glr_solved", "cremad_v2_glr_solved",
                       "cremad_val_glr_solved"],
        "mp": ["mp_cremad"],
    }
    for kind, dirs in sources.items():
        dst_dir = OUT / kind
        dst_dir.mkdir(parents=True, exist_ok=True)
        for m in meta:
            dst = dst_dir / (pathlib.Path(m["file"]).stem + ".npz")
            if dst.exists():
                continue
            for d in dirs:
                src = ROOT / d / dst.name
                if src.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        dst.write_bytes(src.read_bytes())
                    seeded[kind] += 1
                    break
    return seeded


def _nice():
    os.nice(10)


def glr_work(names):
    _nice()
    import cv2
    from ai_edge_litert.interpreter import Interpreter
    out = OUT / "glr_sequence"
    it = Interpreter(model_path=str(ROOT / "glr/model_fp16.tflite"),
                     num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    outs = [d["index"] for d in it.get_output_details()]
    done = failed = 0
    for name in names:
        dst = out / (pathlib.Path(name).stem + ".npz")
        if dst.exists():
            done += 1
            continue
        try:
            cap = cv2.VideoCapture(str(ROOT / "crema-d/VideoFlash" / name))
            lms, vs, idx = [], [], 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                idx += 1
                if idx % 2:
                    continue
                h, w = f.shape[:2]
                side = min(h, w)
                crop = f[(h - side) // 2:(h - side) // 2 + side,
                         (w - side) // 2:(w - side) // 2 + side]
                img = cv2.cvtColor(cv2.resize(crop, (448, 448)),
                                   cv2.COLOR_BGR2RGB)
                it.set_tensor(inp, img[None])
                it.invoke()
                lms.append(it.get_tensor(outs[0])[0])
                vs.append(it.get_tensor(outs[1])[0])
            cap.release()
            np.savez_compressed(
                dst, lm=np.array(lms, dtype=np.float32).reshape(-1, 729, 2),
                var=np.array(vs, dtype=np.float32).reshape(-1, 729, 1))
            done += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("GLR FAIL", name, repr(e), flush=True)
        if done % 200 == 0:
            print("glr", os.getpid(), done, flush=True)
    return done, failed


_SOLVER = None


def _solve_init():
    _nice()
    global _SOLVER
    from batch_solver import BatchSolver
    _SOLVER = BatchSolver()


def solve_work(names):
    done = failed = 0
    reproj = []
    for name in names:
        dst = OUT / "glr_solved" / (pathlib.Path(name).stem + ".npz")
        if dst.exists():
            done += 1
            continue
        try:
            z = np.load(OUT / "glr_sequence" / dst.name)
            if len(z["lm"]) == 0:
                np.savez_compressed(
                    dst, cold=np.zeros((1, 383), dtype=np.float32))
            else:
                cold, r = _SOLVER.solve_batch(z["lm"], z["var"], iters=4)
                reproj.append(float(r.mean()))
                np.savez_compressed(dst, cold=cold.astype(np.float32))
            done += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("SOLVE FAIL", name, repr(e), flush=True)
        if done % 200 == 0:
            print("solve", os.getpid(), done, flush=True)
    return done, failed, reproj


def mp_work(names):
    _nice()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(ROOT / "data/face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True)
    lm = vision.FaceLandmarker.create_from_options(opts)
    done = failed = empty = 0
    for name in names:
        dst = OUT / "mp" / (pathlib.Path(name).stem + ".npz")
        if dst.exists():
            done += 1
            continue
        try:
            cap = cv2.VideoCapture(str(ROOT / "crema-d/VideoFlash" / name))
            bs, pose, gaze, names_bs, idx = [], [], [], None, 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                idx += 1
                if idx % 2:
                    continue
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                r = lm.detect(img)
                if not r.face_blendshapes:
                    continue
                bs.append([c.score for c in r.face_blendshapes[0]])
                names_bs = [c.category_name for c in r.face_blendshapes[0]]
                if r.facial_transformation_matrixes:
                    m = np.array(
                        r.facial_transformation_matrixes[0]).reshape(4, 4)
                    rot = m[:3, :3]
                    pitch = np.arctan2(-rot[2, 1], rot[2, 2])
                    yaw = np.arctan2(rot[2, 0],
                                     np.hypot(rot[2, 1], rot[2, 2]))
                    roll = np.arctan2(-rot[1, 0], rot[0, 0])
                    pose.append([yaw, pitch, roll, m[0, 3], m[1, 3], m[2, 3]])
                if r.face_landmarks:
                    pts = np.array([[p.x, p.y, p.z]
                                    for p in r.face_landmarks[0]])

                    def eye(c, a, b):
                        mid = (pts[a] + pts[b]) / 2
                        wdt = np.linalg.norm(pts[a] - pts[b]) + 1e-9
                        return (pts[c] - mid) / wdt
                    gaze.append(np.concatenate(
                        [eye(468, 33, 133), eye(473, 362, 263)]))
            cap.release()
            if bs:
                b = np.array(bs)
                out = dict(names=names_bs, mean=b.mean(0), peak=b.max(0),
                           std=b.std(0), frames=len(b))
                if pose:
                    po = np.array(pose)
                    out.update(pose_mean=po.mean(0), pose_std=po.std(0),
                               pose_range=po.max(0) - po.min(0))
                if gaze:
                    g = np.array(gaze)
                    out.update(gaze_mean=g.mean(0), gaze_std=g.std(0))
                np.savez_compressed(dst, **out)
            else:
                empty += 1
                np.savez_compressed(dst, frames=0)
            done += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("MP FAIL", name, repr(e), flush=True)
        if done % 200 == 0:
            print("mp", os.getpid(), done, flush=True)
    return done, failed, empty


def audio_features(wav):
    """Identical to extract_cremad_audio.py."""
    import librosa
    y, sr = librosa.load(str(wav), sr=16000)
    yt, _ = librosa.effects.trim(y, top_db=30)
    if len(yt) < sr // 2:
        yt = y
    f0 = librosa.yin(yt, fmin=60, fmax=500, sr=sr)
    rms = librosa.feature.rms(y=yt)[0]
    voiced = rms > np.percentile(rms, 40)
    f0v = f0[voiced] if voiced.sum() > 5 else f0
    cent = librosa.feature.spectral_centroid(y=yt, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(y=yt, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y=yt)[0]
    mfcc = librosa.feature.mfcc(y=yt, sr=sr, n_mfcc=13)

    def stats(a):
        return [float(np.mean(a)), float(np.std(a)),
                float(np.percentile(a, 90) - np.percentile(a, 10))]
    feats = [float(np.log(np.median(f0v) + 1)),
             float(np.std(np.log(f0v + 1))),
             float(np.percentile(f0v, 90) / max(np.percentile(f0v, 10), 1))]
    feats += stats(np.log(rms + 1e-6))
    feats += stats(cent / 1000)
    feats += stats(roll / 1000)
    feats += stats(zcr)
    feats += [float(np.mean(m)) for m in mfcc[1:]]
    feats += [float(np.std(m)) for m in mfcc[1:5]]
    feats += [len(yt) / sr, float(voiced.mean())]
    return feats


def audio_work(rows):
    _nice()
    out, failed = [], 0
    for m in rows:
        try:
            wav = ROOT / "crema-d/AudioWAV" / (
                pathlib.Path(m["file"]).stem + ".wav")
            out.append({**m, "x": audio_features(wav)})
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("AUDIO FAIL", m["file"], repr(e), flush=True)
    return out, failed


def chunks(items, n):
    return [items[i::n] for i in range(n)]


def main():
    # spawn, not fork: forking after litert/mediapipe thread pools
    # deadlocked the librosa/numba audio workers (2026-12-24).
    from multiprocessing import get_context
    Pool = get_context("spawn").Pool
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    for d in ["glr_sequence", "glr_solved", "mp"]:
        (OUT / d).mkdir(exist_ok=True)
    meta = meta_all()
    # refuse to extract from LFS pointers
    pointers = [m["file"] for m in meta
                if (ROOT / "crema-d/VideoFlash" / m["file"])
                .read_bytes()[:20].startswith(b"version https://git")]
    if pointers:
        raise SystemExit(f"{len(pointers)} VideoFlash LFS pointers remain; "
                         "run phase2_lfs_download.py first")
    json.dump(meta, open(OUT / "meta.json", "w"))
    train = sum(1 for m in meta if m["split"] == "train")
    print(f"clips {len(meta)} train {train} val {len(meta)-train}",
          flush=True)
    print("seeded", seed_existing(meta), flush=True)
    names = [m["file"] for m in meta]
    summary = {"clips": len(meta), "train": train,
               "val": len(meta) - train, "stages": {}}

    stage = time.time()
    with Pool(GLR_WORKERS) as pool:
        res = pool.map(glr_work, chunks(names, GLR_WORKERS))
    summary["stages"]["glr"] = {
        "done": sum(r[0] for r in res), "failed": sum(r[1] for r in res),
        "wall_s": round(time.time() - stage, 1)}
    print("GLR", summary["stages"]["glr"], flush=True)

    stage = time.time()
    with Pool(SOLVE_WORKERS, initializer=_solve_init) as pool:
        res = pool.map(solve_work, chunks(names, SOLVE_WORKERS))
    reproj = [x for r in res for x in r[2]]
    summary["stages"]["solve"] = {
        "done": sum(r[0] for r in res), "failed": sum(r[1] for r in res),
        "reproj_mean_new": round(float(np.mean(reproj)), 3) if reproj else None,
        "wall_s": round(time.time() - stage, 1)}
    print("SOLVE", summary["stages"]["solve"], flush=True)

    stage = time.time()
    with Pool(MP_WORKERS) as pool:
        res = pool.map(mp_work, chunks(names, MP_WORKERS))
    summary["stages"]["mp"] = {
        "done": sum(r[0] for r in res), "failed": sum(r[1] for r in res),
        "empty_no_face": sum(r[2] for r in res),
        "wall_s": round(time.time() - stage, 1)}
    print("MP", summary["stages"]["mp"], flush=True)

    stage = time.time()
    with Pool(AUDIO_WORKERS) as pool:
        res = pool.map(audio_work, chunks(meta, AUDIO_WORKERS))
    rows = sorted((r for part, _ in res for r in part),
                  key=lambda r: r["file"])
    json.dump(rows, open(OUT / "audio.json", "w"))
    summary["stages"]["audio"] = {
        "done": len(rows), "failed": sum(r[1] for r in res),
        "dim": len(rows[0]["x"]) if rows else 0,
        "wall_s": round(time.time() - stage, 1)}
    print("AUDIO", summary["stages"]["audio"], flush=True)

    # coverage audit, train/val separate, incl. empty-frame files
    audit = {}
    for kind in ["glr_sequence", "glr_solved", "mp"]:
        counts = {"train": 0, "val": 0, "train_empty": 0, "val_empty": 0}
        for m in meta:
            p = OUT / kind / (pathlib.Path(m["file"]).stem + ".npz")
            if not p.exists():
                continue
            counts[m["split"]] += 1
            z = np.load(p)
            key = "lm" if kind == "glr_sequence" else (
                "cold" if kind == "glr_solved" else None)
            if key and len(z[key]) == 0:
                counts[m["split"] + "_empty"] += 1
            elif kind == "mp" and int(z["frames"]) == 0:
                counts[m["split"] + "_empty"] += 1
        audit[kind] = counts
    audit["audio"] = {
        "train": sum(1 for r in rows if r["split"] == "train"),
        "val": sum(1 for r in rows if r["split"] == "val")}
    summary["audit"] = audit
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)
    failed = sum(s["failed"] for s in summary["stages"].values())
    if failed:
        raise SystemExit(f"{failed} failures; see log")
    print("DONE wall s", summary["wall_s"], flush=True)


if __name__ == "__main__":
    main()
