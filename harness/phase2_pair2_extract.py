#!/usr/bin/env python3
"""Phase-2 pair 2: rich audio features (eGeMAPS-style functionals).

Audio was the weakest modality in pair 1 (dev 56.4 / val 51.1 on the
33-dim A2 set). This extracts a wider functional set with librosa
(no openSMILE in the harness venv; eGeMAPS-inspired, not the official
88-dim set): F0/RMS/spectral sequences -> mean/std/percentiles/slope/
peak-timing/half-diff functionals, MFCC+delta functionals, spectral
contrast, jitter/shimmer proxies, pause/onset statistics, and
thirds-of-clip contour means for prosody. Writes phase2/audio_rich.json
(rows aligned with phase2/meta.json). CREMA-D only. Workers nice(10),
BLAS pinned to 1 thread/worker (pop-os is a CI runner first).
"""
import json
import os
import pathlib
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "phase2"
WORKERS = 6


def funcs(a):
    """8 functionals of a frame sequence."""
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return [0.0] * 8
    t = np.linspace(0.0, 1.0, len(a))
    slope = float(np.polyfit(t, a, 1)[0]) if len(a) > 2 else 0.0
    half = len(a) // 2
    return [float(a.mean()), float(a.std()),
            float(np.percentile(a, 10)), float(np.percentile(a, 90)),
            float(np.percentile(a, 90) - np.percentile(a, 10)),
            slope, float(a.argmax() / max(len(a) - 1, 1)),
            float(a[half:].mean() - a[:half].mean()) if half else 0.0]


def rich_features(wav):
    import librosa
    y, sr = librosa.load(str(wav), sr=16000)
    yt, _ = librosa.effects.trim(y, top_db=30)
    if len(yt) < sr // 2:
        yt = y
    hop = 512
    f0 = librosa.yin(yt, fmin=60, fmax=500, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=yt, hop_length=hop)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    voiced = rms > np.percentile(rms, 40)
    logf0 = np.log(np.maximum(f0, 1.0))
    logrms = np.log(rms + 1e-6)
    cent = librosa.feature.spectral_centroid(y=yt, sr=sr, hop_length=hop)[0] / 1000
    bw = librosa.feature.spectral_bandwidth(y=yt, sr=sr, hop_length=hop)[0] / 1000
    roll = librosa.feature.spectral_rolloff(y=yt, sr=sr, hop_length=hop)[0] / 1000
    flat = librosa.feature.spectral_flatness(y=yt, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y=yt, hop_length=hop)[0]
    contrast = librosa.feature.spectral_contrast(y=yt, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=yt, sr=sr, n_mfcc=13, hop_length=hop)
    dmfcc = librosa.feature.delta(mfcc)

    feats = []
    # prosody sequences (voiced frames for F0)
    feats += funcs(logf0[voiced] if voiced.sum() > 5 else logf0)
    feats += funcs(logrms)
    feats += funcs(logrms[voiced] if voiced.sum() > 5 else logrms)
    # spectral sequences
    for seq in (cent, bw, roll, flat, zcr):
        feats += funcs(seq)
    # spectral contrast bands: mean/std
    for band in contrast:
        feats += [float(band.mean()), float(band.std())]
    # MFCC functionals + delta functionals
    for m in mfcc:
        feats += [float(m.mean()), float(m.std()),
                  float(np.percentile(m, 90) - np.percentile(m, 10))]
    for m in dmfcc:
        feats += [float(np.abs(m).mean()), float(m.std())]
    # jitter / shimmer proxies (consecutive voiced diffs)
    vf = logf0[voiced] if voiced.sum() > 5 else logf0
    feats += [float(np.abs(np.diff(vf)).mean()) if len(vf) > 1 else 0.0,
              float(np.abs(np.diff(logrms)).mean()) if len(logrms) > 1 else 0.0,
              float(np.abs(np.diff(cent)).mean()) if len(cent) > 1 else 0.0]
    # pause / timing statistics
    quiet = rms < np.percentile(rms, 20)
    longest = cur = 0
    for q in quiet:
        cur = cur + 1 if q else 0
        longest = max(longest, cur)
    onset = librosa.onset.onset_strength(y=yt, sr=sr, hop_length=hop)
    feats += [len(yt) / sr, float(voiced.mean()), float(quiet.mean()),
              longest / max(n, 1),
              float((onset > np.percentile(onset, 90)).mean()),
              float(onset.std())]
    # thirds contour (phase) for prosody
    for seq in (logf0, logrms, cent):
        k = max(len(seq) // 3, 1)
        feats += [float(seq[:k].mean()), float(seq[k:2 * k].mean()),
                  float(seq[2 * k:].mean())]
    return feats


def _nice():
    os.nice(10)


def work(rows):
    _nice()
    out, failed = [], 0
    for m in rows:
        try:
            wav = ROOT / "crema-d/AudioWAV" / (pathlib.Path(m["file"]).stem + ".wav")
            out.append({**m, "x": rich_features(wav)})
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", m["file"], repr(e), flush=True)
    return out, failed


def main():
    from multiprocessing import get_context
    t0 = time.time()
    meta = json.load(open(OUT / "meta.json"))
    chunks = [meta[i::WORKERS] for i in range(WORKERS)]
    with get_context("spawn").Pool(WORKERS) as pool:
        res = pool.map(work, chunks)
    rows = sorted((r for part, _ in res for r in part), key=lambda r: r["file"])
    failed = sum(f for _, f in res)
    dims = {len(r["x"]) for r in rows}
    assert len(dims) == 1, dims
    json.dump(rows, open(OUT / "audio_rich.json", "w"))
    print(f"DONE rows={len(rows)} dim={dims.pop()} failed={failed} "
          f"wall_s={time.time() - t0:.1f}", flush=True)
    if failed:
        raise SystemExit(f"{failed} failures")


if __name__ == "__main__":
    main()
