"""Phase-2 pair 1 academic (task C): full CREMA-D training comparison.

Train pool: CREMA-D actors 1001-1080 (6,540 clips). Validation:
actors 1081-1091 (902 clips), frozen, zero tuning. Dev: 5-fold
actor-grouped CV inside the train pool. Protocol identical to
pair4_eval.py: mean+peak features, per-actor neutral calibration
(leave-one-out for neutral clips), GNM actor_scale, audio A2
per-speaker neutral normalization + logreg, late log-linear fusion
w=0.5 frozen. Main config: HistGradientBoosting (150 iter, lr 0.08,
15 leaves, top-200 variance features). Cells: XGBoost / LightGBM
with fixed, untuned hyperparameters on identical features.
6 labels (CREMA-D has no SURPRISE). One train clip
(1076_MTI_SAD_XX) has no MediaPipe face: dropped from the
blendshape path only (6,539 train clips there); GNM/audio keep it.
Calibration uses each actor's own neutral clips (enrollment
assumption, same as pair 4); actor_scale global std is computed
per pool (unsupervised). Run from the harness dir holding phase2/.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, pathlib, csv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path('.')
P2 = ROOT / 'phase2'
LABELS = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]

meta = json.load(open(P2 / 'meta.json'))
audio = {r['file']: r['x'] for r in json.load(open(P2 / 'audio.json'))}
assert all(m['emotion'] in LABELS for m in meta), 'unexpected label'
pools = {}
for split in ['train', 'val']:
    rows = [m for m in meta if m['split'] == split]
    y = np.array([m['emotion'] for m in rows])
    act = np.array([m['actor'] for m in rows])
    gnm, bs, aud = [], [], []
    for m in rows:
        stem = pathlib.Path(m['file']).stem
        S = np.load(P2 / 'glr_solved' / (stem + '.npz'))['cold'].astype(np.float64)
        gnm.append(np.concatenate([S.mean(0), np.abs(S).max(0)]))
        z = np.load(P2 / 'mp' / (stem + '.npz'), allow_pickle=True)
        if int(z['frames']) == 0:
            bs.append(np.full(104, np.nan))
        else:
            bs.append(np.concatenate([z['mean'], z['peak']]).astype(np.float64))
        aud.append(audio[m['file']])
    pools[split] = dict(rows=rows, y=y, act=act, gnm=np.array(gnm),
                        bs=np.array(bs), aud=np.array(aud, dtype=np.float64))
    print(split, pools[split]['gnm'].shape, pools[split]['bs'].shape,
          pools[split]['aud'].shape, 'bs nan rows',
          int(np.isnan(pools[split]['bs'][:, 0]).sum()), flush=True)


def calibrate(X, y, actors, level):
    Xc = X.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == 'NEUTRAL'))[0]
        if len(neu) == 0:
            continue
        for i in np.where(actors == a)[0]:
            if y[i] == 'NEUTRAL' and len(neu) > 1:
                m = (np.nansum(X[neu, :level], 0) - np.nan_to_num(X[i, :level])) / (len(neu) - 1)
            else:
                m = np.nanmean(X[neu, :level], 0)
            Xc[i, :level] = X[i, :level] - m
    return Xc


def actor_scale(Xc, y, actors):
    out = Xc.copy(); glob = np.nanstd(Xc, 0) + 1e-9
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == 'NEUTRAL'))[0]
        if len(neu) == 0:
            continue
        s = np.sqrt(0.5 * np.nanstd(Xc[neu], 0) ** 2 + 0.5 * glob ** 2) + 1e-9
        out[actors == a] = Xc[actors == a] / s * glob
    return out


def audio_A2(Xa, y, actors):
    out = Xa.copy(); glob = Xa.std(0)
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == 'NEUTRAL'))[0]
        for i in np.where(actors == a)[0]:
            others = neu[neu != i] if y[i] == 'NEUTRAL' else neu
            mu = Xa[others].mean(0)
            sd = np.sqrt(0.5 * Xa[others].std(0) ** 2 + 0.5 * glob ** 2) + 1e-9
            out[i] = (Xa[i] - mu) / sd * glob
    return out


def to_probs(clf, Xte):
    p = clf.predict_proba(Xte)
    out = np.zeros((len(Xte), len(LABELS)))
    for j, c in enumerate(clf.classes_):
        out[:, c if isinstance(c, (int, np.integer)) else LABELS.index(c)] = p[:, j]
    return out


def select(Xtr, k=200):
    return np.argsort(-np.nanvar(Xtr, 0))[:min(k, Xtr.shape[1])]


def hgb_probs(Xtr, ytr, Xte):
    sel = select(Xtr)
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                         max_leaf_nodes=15)
    clf.fit(np.nan_to_num(Xtr[:, sel]), ytr)
    return to_probs(clf, np.nan_to_num(Xte[:, sel]))


def xgb_probs(Xtr, ytr, Xte):
    from xgboost import XGBClassifier
    sel = select(Xtr)
    clf = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                        subsample=0.9, colsample_bytree=0.8,
                        tree_method='hist', n_jobs=8)
    clf.fit(np.nan_to_num(Xtr[:, sel]),
            np.array([LABELS.index(c) for c in ytr]))
    return to_probs(clf, np.nan_to_num(Xte[:, sel]))


def lgbm_probs(Xtr, ytr, Xte):
    from lightgbm import LGBMClassifier
    sel = select(Xtr)
    clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                         subsample=0.9, colsample_bytree=0.8, n_jobs=8,
                         verbose=-1)
    clf.fit(np.nan_to_num(Xtr[:, sel]), ytr)
    return to_probs(clf, np.nan_to_num(Xte[:, sel]))


def logreg_probs(Xtr, ytr, Xte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    clf.fit(Xtr, ytr)
    return to_probs(clf, Xte)


def acc(probs, y):
    return float((np.array(LABELS)[probs.argmax(1)] == y).mean())


def fuse(pf, pa, w=0.5):
    return w * np.log(np.maximum(pf, 1e-6)) + (1 - w) * np.log(np.maximum(pa, 1e-6))


def per_class(probs, y):
    pred = np.array(LABELS)[probs.argmax(1)]
    return {l: [int(((pred == l) & (y == l)).sum()), int((y == l).sum())]
            for l in LABELS}


tr, va = pools['train'], pools['val']
feats = {}
for name, P in pools.items():
    feats[name] = {
        'gnm': actor_scale(calibrate(P['gnm'], P['y'], P['act'], 383), P['y'], P['act']),
        'blendshape': calibrate(P['bs'], P['y'], P['act'], 52),
        'audio': audio_A2(P['aud'], P['y'], P['act']),
    }
# blendshape: drop no-face rows from train (none in val)
bs_ok = ~np.isnan(feats['train']['blendshape'][:, 0])
print('blendshape train usable', int(bs_ok.sum()), '/', len(bs_ok), flush=True)

folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr['y'])), tr['y'], tr['act']))
print('fold test sizes', [len(te) for _, te in folds],
      'actors/fold', [len(set(tr['act'][te])) for _, te in folds], flush=True)


def dev_val_probs(Xtr_all, Xva, fn, ok=None):
    ok = np.ones(len(tr['y']), bool) if ok is None else ok
    dev = np.zeros((len(tr['y']), len(LABELS)))
    for tri, tei in folds:
        tri = tri[ok[tri]]
        dev[tei] = fn(Xtr_all[tri], tr['y'][tri], Xtr_all[tei])
    val = fn(Xtr_all[ok], tr['y'][ok], Xva)
    return dev, val


results = {}
aud_dev, aud_val = dev_val_probs(feats['train']['audio'], feats['val']['audio'],
                                 logreg_probs)
results['_audio'] = dict(dev=acc(aud_dev, tr['y']), val=acc(aud_val, va['y']),
                         per_class_val=per_class(aud_val, va['y']),
                         per_class_dev=per_class(aud_dev, tr['y']))
print('audio dev', round(results['_audio']['dev'], 4),
      'val', round(results['_audio']['val'], 4), flush=True)

MODELS = {'hgb': hgb_probs, 'xgboost': xgb_probs, 'lightgbm': lgbm_probs}
for path in ['gnm', 'blendshape']:
    ok = bs_ok if path == 'blendshape' else None
    for mname, fn in MODELS.items():
        dev, val = dev_val_probs(feats['train'][path], feats['val'][path], fn, ok)
        # dev accuracy over rows with a face for blendshape (1 row excluded)
        dev_mask = bs_ok if path == 'blendshape' else np.ones(len(tr['y']), bool)
        r = dict(
            face_dev=acc(dev[dev_mask], tr['y'][dev_mask]),
            face_val=acc(val, va['y']),
            fused_dev=acc(fuse(dev, aud_dev)[dev_mask], tr['y'][dev_mask]),
            fused_val=acc(fuse(val, aud_val), va['y']),
            per_class_val_face=per_class(val, va['y']),
            per_class_val_fused=per_class(fuse(val, aud_val), va['y']),
            per_class_dev_fused=per_class(fuse(dev, aud_dev)[dev_mask],
                                          tr['y'][dev_mask]),
        )
        r['gap_fused'] = r['fused_val'] - r['fused_dev']
        results[f'{path}_{mname}'] = r
        print(path, mname, {k: round(v, 4) for k, v in r.items()
                            if isinstance(v, float)}, flush=True)

json.dump(results, open(ROOT / 'phase2_pair1_results.json', 'w'), indent=1)
with open(ROOT / 'phase2_pair1_results.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['config', 'face_dev', 'face_val', 'audio_dev', 'audio_val',
                'fused_dev', 'fused_val', 'gap_fused_pt'])
    for k, r in results.items():
        if k == '_audio':
            continue
        w.writerow([k] + [round(100 * r[c], 2) for c in
                          ['face_dev', 'face_val']] +
                   [round(100 * results['_audio']['dev'], 2),
                    round(100 * results['_audio']['val'], 2)] +
                   [round(100 * r[c], 2) for c in ['fused_dev', 'fused_val']] +
                   [round(100 * r['gap_fused'], 2)])
print('DONE')
