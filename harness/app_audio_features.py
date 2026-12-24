#!/usr/bin/env python3
"""Exact Python port of the app streaming audio estimator
(base/AudioFeatures.kt + emotion/AudioWindowFeatures.kt) and the live
audio segment protocol (trailing 2.5 s span ending at the last
VAD-voiced frame). Single source for training/export/eval so the
shipped audio model is trained on the estimator the app runs.
"""
import os
import pathlib

import numpy as np

SR = 16000
FRAME = 512
SEG_FRAMES = 78  # 2.5 s at 32 ms hop


def _mel_filters(count=26):
    def hz2mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    lo, hi = hz2mel(80.0), hz2mel(7600.0)
    pts = mel2hz(np.linspace(lo, hi, count + 2))
    hz = np.arange(FRAME // 2) * SR / FRAME
    F = np.zeros((count, FRAME // 2))
    for f in range(count):
        l, c, r = pts[f], pts[f + 1], pts[f + 2]
        F[f] = np.where((hz <= l) | (hz >= r), 0.0,
                        np.where(hz <= c, (hz - l) / (c - l),
                                 (r - hz) / (r - c)))
    return F


_MEL = _mel_filters()
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / (FRAME - 1))


def app_frames(y):
    """y: float waveform @16k. Returns per-frame dict arrays, mirroring
    MicAudioSource (noise floor update before extract) + AudioFeatures."""
    n = len(y) // FRAME
    frames = y[:n * FRAME].reshape(n, FRAME).astype(np.float64)
    rms = np.sqrt((frames ** 2).mean(1))
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    noise, voiced = -60.0, np.zeros(n, bool)
    for i in range(n):
        level = db[i]
        noise += (0.3 if level < noise else 0.005) * (level - noise)
        voiced[i] = db[i] > noise + 12 and rms[i] > 0.003
    mag = np.abs(np.fft.rfft(frames * _HANN, axis=1))[:, :FRAME // 2]
    freqs = np.arange(FRAME // 2) * SR / FRAME
    cent = (mag @ freqs) / np.maximum(mag.sum(1), 1e-12)
    cum = np.cumsum(mag, axis=1)
    roll_idx = (cum >= 0.85 * cum[:, -1:]).argmax(1)
    roll = freqs[roll_idx]
    zcr = (np.diff(frames >= 0, axis=1) != 0).mean(1)
    energies = np.log(np.maximum((mag ** 2) @ _MEL.T, 1e-10))
    mfcc = np.stack([
        energies @ np.cos(np.pi * (c + 1) *
                          (np.arange(26) + 0.5) / 26) for c in range(12)],
        axis=1)
    f0 = np.zeros(n)
    for i in np.where(voiced)[0]:
        s = frames[i]
        energy = (s ** 2).sum()
        if energy <= 0:
            continue
        best, best_lag = 0.0, -1
        for lag in range(SR // 500, min(SR // 60, FRAME - 1) + 1):
            corr = (s[:FRAME - lag] * s[lag:]).sum() / energy
            if corr > best:
                best, best_lag = corr, lag
        if best > 0.3 and best_lag > 0:
            f0[i] = SR / best_lag
    return dict(voiced=voiced, f0=f0, log_rms=np.log(np.maximum(rms, 1e-6)),
                cent=cent, roll=roll, zcr=zcr, mfcc=mfcc)


def app_window_features(fr):
    """Port of AudioWindowFeatures.compute over the given frames."""
    n = len(fr["voiced"])
    if n < 8:
        return None
    voiced = fr["voiced"]
    f0 = fr["f0"][voiced & (fr["f0"] > 0)]
    if len(f0) == 0:
        f0 = np.array([120.0])

    def stats(a):
        return [a.mean(), a.std(),
                np.percentile(a, 90) - np.percentile(a, 10)]
    out = [np.log(np.median(f0) + 1), np.std(np.log(f0 + 1)),
           np.percentile(f0, 90) / max(np.percentile(f0, 10), 1.0)]
    out += stats(fr["log_rms"])
    out += stats(fr["cent"] / 1000)
    out += stats(fr["roll"] / 1000)
    out += stats(fr["zcr"])
    out += list(fr["mfcc"].mean(0))
    out += list(fr["mfcc"][:, :4].std(0))
    out += [n * 0.032, voiced.mean()]
    return np.array(out)


def slice_frames(fr, idx):
    return {k: v[idx] for k, v in fr.items()}




def segment_features(y):
    """Live audio segment: trailing 2.5 s ending at last voiced frame.
    Returns (33-dim features, n_voiced_frames_in_clip)."""
    fr = app_frames(y)
    voiced = np.where(fr["voiced"])[0]
    if len(voiced) == 0:
        return app_window_features(fr), 0
    end = voiced[-1]
    start = max(0, end - SEG_FRAMES + 1)
    return app_window_features(slice_frames(fr, slice(start, end + 1))), \
        int(len(voiced))


def _extract_one(args):
    root, m = args
    os.nice(10)
    import librosa
    wav = pathlib.Path(root) / "crema-d" / "AudioWAV" / \
        (pathlib.Path(m["file"]).stem + ".wav")
    y, _ = librosa.load(str(wav), sr=SR)
    x, nv = segment_features(y)
    return m["file"], x, nv


def extract_audio(root, meta, cache):
    """Segment features for meta rows (order preserved), cached npz."""
    cache = pathlib.Path(cache)
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["nvoiced"]
    from multiprocessing import get_context
    with get_context("spawn").Pool(8) as pool:
        res = pool.map(_extract_one, [(str(root), m) for m in meta],
                       chunksize=64)
    by = {f: (x, nv) for f, x, nv in res}
    x = np.array([by[m["file"]][0] for m in meta])
    nv = np.array([by[m["file"]][1] for m in meta])
    np.savez(cache, x=x, nvoiced=nv)
    return x, nv
