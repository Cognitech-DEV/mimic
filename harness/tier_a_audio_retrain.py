#!/usr/bin/env python3
"""Tier A audio from-scratch retrain (licence-clean shipped route).

Question (Kiji, 2026-12-26): fine-tuning Tier B-trained weights on
Tier A data does not launder them (docs/license-policy.md). This
measures the clean route's cost: audio model trained FROM SCRATCH on
Tier A train splits only -- Emozionalmente train (CC BY 4.0) +
EmoDB train (CC BY 4.0) -- rich functionals (phase2_pair2_extract),
A2 per-actor neutral enrollment, LightGBM primary config
pre-selected from phase-2 pair 2 (A7), logreg C=0.5 secondary.
No selection on the test side.

Evaluation:
  1. 5-fold speaker-grouped CV OOF inside Tier A train (6-class;
     surprise/boredom dropped).
  2. Frozen final model (all Tier A train) on consumed CREMA-D eval
     actors 1081-1091 (902 clips, aggregate only, ODbL attribution;
     features reused from phase2/audio_rich.json).
Emozionalmente dev/test and EmoDB test are untouched certification
reserve: this script reads ONLY the train split files and asserts
the actor sets. Whole-clip protocol; streaming sensory numbers are
not measured here.

Pre-registered prediction/kill criterion:
results/experiment-registry/registry.csv exp-tier-a-audio-retrain.
Run from the harness dir holding t1-corpora/ and phase2/.
Workers nice(10), BLAS 1 thread (pop-os is a CI runner first).
"""
import csv
import json
import os
import pathlib
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
T1 = ROOT / "t1-corpora"
CACHE = ROOT / "tier_a_cache" / "audio_rich_tier_a.json"
WORKERS = int(os.environ.get("TIER_A_WORKERS", "3"))
LABELS = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]
EMAP = {"anger": "ANGRY", "disgust": "DISGUST", "fear": "FEAR",
        "joy": "HAPPY", "happiness": "HAPPY",
        "neutrality": "NEUTRAL", "neutral": "NEUTRAL",
        "sadness": "SAD"}  # surprise / boredom dropped (6-class)


def tier_a_rows():
    rows = []
    emoz = T1 / "emozionalmente/extracted/emozionalmente"
    with open(emoz / "metadata/split/train.csv") as f:
        for r in csv.DictReader(f):
            lab = EMAP.get(r["emotion_expressed"].strip().lower())
            if lab is None:
                continue
            rows.append(dict(corpus="emozionalmente", file=r["file_name"],
                             actor="emoz:" + r["actor"], emotion=lab,
                             wav=str(emoz / "audio" / r["file_name"])))
    emodb = T1 / "emodb/extracted/emodb"
    speaker = {}
    with open(emodb / "db.files.csv") as f:
        for r in csv.DictReader(f):
            speaker[r["file"]] = r["speaker"]
    with open(emodb / "db.emotion.categories.train.gold_standard.csv") as f:
        for r in csv.DictReader(f):
            lab = EMAP.get(r["emotion"].strip().lower())
            if lab is None:
                continue
            rows.append(dict(corpus="emodb", file=r["file"],
                             actor="emodb:" + speaker[r["file"]],
                             emotion=lab, wav=str(emodb / r["file"])))
    # Hard guard: train partitions only, by construction above.
    emoz_actors = {r["actor"] for r in rows if r["corpus"] == "emozionalmente"}
    emodb_actors = {r["actor"] for r in rows if r["corpus"] == "emodb"}
    assert emodb_actors == {f"emodb:{s}" for s in (3, 8, 9, 10, 11, 13)}, \
        emodb_actors
    print(f"tier A train rows={len(rows)} emoz_actors={len(emoz_actors)} "
          f"emodb_actors={len(emodb_actors)}", flush=True)
    return rows


def _nice():
    os.nice(10)


def work(batch):
    _nice()
    from phase2_pair2_extract import rich_features
    out = []
    for r in batch:
        out.append({**{k: r[k] for k in ("corpus", "file", "actor",
                                         "emotion")},
                    "x": rich_features(pathlib.Path(r["wav"]))})
    return out


def extract(rows):
    cache = {}
    if CACHE.exists():
        cache = {(r["corpus"], r["file"]): r
                 for r in json.load(open(CACHE))}
    todo = [r for r in rows if (r["corpus"], r["file"]) not in cache]
    print(f"cache hit={len(rows) - len(todo)} todo={len(todo)}", flush=True)
    if todo:
        from multiprocessing import get_context
        t0 = time.time()
        chunks = [todo[i::WORKERS] for i in range(WORKERS)]
        with get_context("spawn").Pool(WORKERS) as pool:
            for part in pool.imap_unordered(work, chunks):
                for r in part:
                    cache[(r["corpus"], r["file"])] = r
                CACHE.parent.mkdir(exist_ok=True)
                json.dump(sorted(cache.values(),
                                 key=lambda r: (r["corpus"], r["file"])),
                          open(CACHE, "w"))
                print(f"extracted {len(cache)}/{len(rows)} "
                      f"{time.time() - t0:.0f}s", flush=True)
    return [cache[(r["corpus"], r["file"])] for r in rows]


def audio_a2(X, y, actors):
    """Per-actor neutral enrollment normalization (pair-1 A2)."""
    out = X.copy()
    glob = X.std(0)
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == "NEUTRAL"))[0]
        if len(neu) == 0:
            continue
        for i in np.where(actors == a)[0]:
            others = neu[neu != i] if y[i] == "NEUTRAL" else neu
            if len(others) == 0:
                continue
            mu = X[others].mean(0)
            sd = np.sqrt(0.5 * X[others].std(0) ** 2
                         + 0.5 * glob ** 2) + 1e-9
            out[i] = (X[i] - mu) / sd * glob
    return out


def to_probs(clf, X):
    p = clf.predict_proba(X)
    out = np.zeros((len(X), len(LABELS)))
    for j, c in enumerate(clf.classes_):
        out[:, LABELS.index(c)] = p[:, j]
    return out


def fit_predict(name, Xtr, ytr, Xte):
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                             num_leaves=15, subsample=0.9,
                             colsample_bytree=0.8, n_jobs=2, verbose=-1,
                             random_state=0)
    else:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, C=0.5, random_state=0))
    clf.fit(np.nan_to_num(Xtr), ytr)
    return to_probs(clf, np.nan_to_num(Xte))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, c - h)), float(min(1, c + h))]


def cluster_ci(correct, actors, seed=0, reps=2000):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(actors))
    by = {a: correct[actors == a] for a in uniq}
    vals = []
    for _ in range(reps):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals.append(np.concatenate([by[a] for a in pick]).mean())
    return [float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5))]


def metrics(probs, y, actors):
    pred = np.array(LABELS)[probs.argmax(1)]
    correct = (pred == y).astype(float)
    conf = probs.max(1)
    ece = 0.0
    for lo in np.arange(0, 1, 0.1):
        m = (conf >= lo) & (conf < lo + 0.1)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return dict(
        n=int(len(y)), actors=int(len(set(actors))),
        acc=float(correct.mean()),
        wilson95=wilson(int(correct.sum()), len(y)),
        cluster95=cluster_ci(correct, np.asarray(actors)),
        ece=float(ece),
        per_class={l: dict(recall=float(
            ((pred == l) & (y == l)).sum() / max((y == l).sum(), 1)),
            n=int((y == l).sum())) for l in LABELS})


def main():
    t0 = time.time()
    rows = extract(tier_a_rows())
    X = np.array([r["x"] for r in rows], dtype=np.float64)
    y = np.array([r["emotion"] for r in rows])
    act = np.array([r["actor"] for r in rows])
    corpus = np.array([r["corpus"] for r in rows])
    print("X", X.shape, {l: int((y == l).sum()) for l in LABELS},
          flush=True)
    Xa = audio_a2(X, y, act)

    from sklearn.model_selection import GroupKFold
    result = {"protocol": "whole-clip rich functionals + A2 enrollment; "
                          "6-class; streaming sensory unmeasured",
              "tier_a_train": {"n": int(len(y)),
                               "actors": int(len(set(act))),
                               "by_corpus": {c: int((corpus == c).sum())
                                             for c in sorted(set(corpus))}},
              "cv": {}, "crema_eval": {}}
    for name in ("lgbm", "logreg"):
        oof = np.zeros((len(y), len(LABELS)))
        for tr, te in GroupKFold(5).split(Xa, y, act):
            oof[te] = fit_predict(name, Xa[tr], y[tr], Xa[te])
        result["cv"][name] = metrics(oof, y, act)
        for c in sorted(set(corpus)):
            m = corpus == c
            result["cv"][name][f"acc_{c}"] = float(
                (np.array(LABELS)[oof[m].argmax(1)] == y[m]).mean())
        print(name, "CV", result["cv"][name]["acc"], flush=True)

    # Frozen final model -> consumed CREMA-D eval (aggregate, ODbL).
    meta = json.load(open(ROOT / "phase2/meta.json"))
    rich = {r["file"]: r["x"]
            for r in json.load(open(ROOT / "phase2/audio_rich.json"))}
    va = [m for m in meta if m["split"] == "val"]
    assert {m["actor"] for m in va} == set(range(1081, 1092))
    Xv = np.array([rich[m["file"]] for m in va], dtype=np.float64)
    yv = np.array([m["emotion"] for m in va])
    actv = np.array([str(m["actor"]) for m in va])
    for name in ("lgbm", "logreg"):
        p_enr = fit_predict(name, Xa, y, audio_a2(Xv, yv, actv))
        result["crema_eval"][name + "_enrolled"] = metrics(p_enr, yv, actv)
        p_pop = fit_predict(name, X, y, Xv)
        result["crema_eval"][name + "_population"] = metrics(p_pop, yv, actv)
        print(name, "CREMA enrolled",
              result["crema_eval"][name + "_enrolled"]["acc"],
              "population",
              result["crema_eval"][name + "_population"]["acc"], flush=True)

    result["wall_s"] = time.time() - t0
    json.dump(result, open(ROOT / "tier_a_results.json", "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
