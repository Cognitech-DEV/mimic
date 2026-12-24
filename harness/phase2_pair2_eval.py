"""Phase-2 pair 2 academic: audio weakest-modality + FEAR dynamics.

Protocol (changed from pair 1, stated plainly): CREMA-D has 91 actors
(1001-1091) and pair 1 consumed all of them (train 1001-1080, val
1081-1091). No fresh actor segment exists. Primary metric is therefore
dev = the same 5-fold actor-grouped CV inside the train pool as pair 1
(GroupKFold, deterministic); ALL cell selection / tuning in this pair
uses dev OOF only. Actors 1081-1091 are reported secondarily as a
CONSUMED check (models trained on the full train pool) — not a
zero-tuning validation claim. Fusion w=0.5 frozen for headline
numbers; dev-OOF w sweep and FEAR log-bias sweep reported separately.
Training data CREMA-D only (ODbL/DbCL); no RAVDESS weights.

Cells:
  audio: A0 pair-1 33-dim logreg C=0.5 + A2 (control);
         rich eGeMAPS-style functionals (phase2_pair2_extract.py,
         ~150-dim) x {logreg C in 0.1/0.5/2 + A2, logreg raw (no A2),
         logreg class_weight=balanced, HGB, LightGBM};
         base+rich concat logreg + A2.
  face GNM (HGB main config as pair 1): G0 mean+|peak| (control);
         G1 +std; G2 +std+mean|vel|+mean|acc| (MA3-smoothed sequence);
         G3 +phase (thirds diffs + per-dim peak timing);
         G4 all dynamics, top-400; G5 dynamics only;
         G2 with class_weight=balanced; LightGBM on G0/G2.
  face blendshape: B0 mean+peak (control); B1 +std+pose+gaze aggregates.
Feature selection: top-k by one-way ANOVA F inside each training fold
(pair 1 used variance; F is scale-free across heterogeneous blocks —
G0/B0/A0 controls are re-run under this protocol for comparability).
Calibration / actor_scale / audio A2 identical to pair 1 (per-actor
neutral enrollment assumption). Run from the harness dir holding phase2/.
"""
import warnings; warnings.filterwarnings('ignore')
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np, json, pathlib, csv, time
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.feature_selection import f_classif

ROOT = pathlib.Path('.')
P2 = ROOT / 'phase2'
LABELS = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]
t0 = time.time()

meta = json.load(open(P2 / 'meta.json'))
aud33 = {r['file']: r['x'] for r in json.load(open(P2 / 'audio.json'))}
audrich = {r['file']: r['x'] for r in json.load(open(P2 / 'audio_rich.json'))}
actors_all = sorted({m['actor'] for m in meta})
print('actors', actors_all[0], '-', actors_all[-1], 'count', len(actors_all),
      'clips', len(meta), flush=True)


def face_blocks(stem):
    S = np.load(P2 / 'glr_solved' / (stem + '.npz'))['cold'].astype(np.float64)
    if len(S) == 1:
        S = np.repeat(S, 3, 0)
    Sp = np.pad(S, ((1, 1), (0, 0)), mode='edge')
    Sm = (Sp[:-2] + S + Sp[2:]) / 3  # MA3 smoothing before vel/acc
    vel = np.diff(Sm, axis=0)
    acc = np.diff(vel, axis=0) if len(vel) > 1 else np.zeros_like(vel)
    k = max(len(S) // 3, 1)
    t1, t2, t3 = S[:k].mean(0), S[k:2 * k].mean(0), S[2 * k:].mean(0)
    dev = np.abs(S - S.mean(0))
    peaktime = dev.argmax(0) / max(len(S) - 1, 1)
    norm = np.linalg.norm(dev, axis=1)
    scalars = np.array([norm.argmax() / max(len(S) - 1, 1),
                        np.linalg.norm(vel, axis=1).argmax() / max(len(vel) - 1, 1),
                        norm.std() / (norm.mean() + 1e-9), len(S)])
    return {
        'base': np.concatenate([S.mean(0), np.abs(S).max(0)]),
        'std': S.std(0),
        'vel': np.abs(vel).mean(0),
        'acc': np.abs(acc).mean(0) if len(acc) else np.zeros(S.shape[1]),
        'phase': np.concatenate([t2 - (t1 + t3) / 2, t3 - t1]),
        'peaktime': peaktime,
        'scalars': scalars,
    }


cache = P2 / 'face_dyn_cache.npz'
if cache.exists():
    z = np.load(cache)
    blocks = {k: z[k] for k in z.files}
    print('face blocks from cache', {k: v.shape for k, v in blocks.items()}, flush=True)
else:
    per = [face_blocks(pathlib.Path(m['file']).stem) for m in meta]
    blocks = {k: np.array([p[k] for p in per]) for k in per[0]}
    np.savez_compressed(cache, **blocks)
    print('face blocks computed', {k: v.shape for k, v in blocks.items()},
          f'{time.time()-t0:.0f}s', flush=True)

pools = {}
for split in ['train', 'val']:
    idx = np.array([i for i, m in enumerate(meta) if m['split'] == split])
    rows = [meta[i] for i in idx]
    bs, bsx = [], []
    for m in rows:
        stem = pathlib.Path(m['file']).stem
        z = np.load(P2 / 'mp' / (stem + '.npz'), allow_pickle=True)
        if int(z['frames']) == 0:
            bs.append(np.full(104, np.nan)); bsx.append(np.full(82, np.nan))
        else:
            bs.append(np.concatenate([z['mean'], z['peak']]).astype(np.float64))
            bsx.append(np.concatenate([z['std'], z['pose_mean'], z['pose_std'],
                                       z['pose_range'], z['gaze_mean'],
                                       z['gaze_std']]).astype(np.float64))
    pools[split] = dict(
        rows=rows, idx=idx,
        y=np.array([m['emotion'] for m in rows]),
        act=np.array([m['actor'] for m in rows]),
        aud33=np.array([aud33[m['file']] for m in rows], dtype=np.float64),
        audrich=np.array([audrich[m['file']] for m in rows], dtype=np.float64),
        bs=np.array(bs), bsx=np.array(bsx),
        **{f'gnm_{k}': v[idx] for k, v in blocks.items()})
    print(split, len(rows), 'actors', len(set(pools[split]['act'])), flush=True)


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


def fsel(Xtr, ytr, k):
    F, _ = f_classif(np.nan_to_num(Xtr), ytr)
    return np.argsort(-np.nan_to_num(F))[:min(k, Xtr.shape[1])]


def hgb(k=200, balanced=False):
    def fn(Xtr, ytr, Xte):
        sel = fsel(Xtr, ytr, k)
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            class_weight='balanced' if balanced else None,
            random_state=0)
        clf.fit(np.nan_to_num(Xtr[:, sel]), ytr)
        return to_probs(clf, np.nan_to_num(Xte[:, sel]))
    return fn


def lgbm(k=200):
    def fn(Xtr, ytr, Xte):
        from lightgbm import LGBMClassifier
        sel = fsel(Xtr, ytr, k)
        clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                             subsample=0.9, colsample_bytree=0.8, n_jobs=4,
                             verbose=-1, random_state=0)
        clf.fit(np.nan_to_num(Xtr[:, sel]), ytr)
        return to_probs(clf, np.nan_to_num(Xte[:, sel]))
    return fn


def logreg(C=0.5, balanced=False):
    def fn(Xtr, ytr, Xte):
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, C=C,
            class_weight='balanced' if balanced else None,
            random_state=0))
        clf.fit(np.nan_to_num(Xtr), ytr)
        return to_probs(clf, np.nan_to_num(Xte))
    return fn


def acc(probs, y):
    return float((np.array(LABELS)[probs.argmax(1)] == y).mean())


def per_class(probs, y):
    pred = np.array(LABELS)[probs.argmax(1)]
    return {l: [int(((pred == l) & (y == l)).sum()), int((y == l).sum())]
            for l in LABELS}


tr, va = pools['train'], pools['val']
F = {}
for name, P in pools.items():
    gbase = actor_scale(calibrate(P['gnm_base'], P['y'], P['act'], 383),
                        P['y'], P['act'])
    F[name] = {
        'aud33_a2': audio_A2(P['aud33'], P['y'], P['act']),
        'audrich_a2': audio_A2(P['audrich'], P['y'], P['act']),
        'audrich_raw': P['audrich'],
        'audboth_a2': audio_A2(np.hstack([P['aud33'], P['audrich']]),
                               P['y'], P['act']),
        'G0': gbase,
        'G1': np.hstack([gbase, P['gnm_std']]),
        'G2': np.hstack([gbase, P['gnm_std'], P['gnm_vel'], P['gnm_acc'],
                         P['gnm_scalars']]),
        'G3': np.hstack([gbase, P['gnm_phase'], P['gnm_peaktime'],
                         P['gnm_scalars']]),
        'G4': np.hstack([gbase, P['gnm_std'], P['gnm_vel'], P['gnm_acc'],
                         P['gnm_phase'], P['gnm_peaktime'], P['gnm_scalars']]),
        'G5': np.hstack([P['gnm_std'], P['gnm_vel'], P['gnm_acc'],
                         P['gnm_phase'], P['gnm_peaktime'], P['gnm_scalars']]),
        'B0': calibrate(P['bs'], P['y'], P['act'], 52),
        'B1': np.hstack([calibrate(P['bs'], P['y'], P['act'], 52), P['bsx']]),
    }
print('feature dims', {k: v.shape[1] for k, v in F['train'].items()}, flush=True)

folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr['y'])), tr['y'], tr['act']))
print('fold test sizes', [len(te) for _, te in folds],
      'actors/fold', [sorted(set(tr['act'][te]))[:2] for _, te in folds], flush=True)
bs_ok = ~np.isnan(F['train']['B0'][:, 0])

CELLS = [
    # name, feature key, model fn, drop-nan-face rows?
    ('A0_base33_logreg', 'aud33_a2', logreg(0.5), False),
    ('A1_rich_logregC0.5', 'audrich_a2', logreg(0.5), False),
    ('A2_rich_logregC0.1', 'audrich_a2', logreg(0.1), False),
    ('A3_rich_logregC2', 'audrich_a2', logreg(2.0), False),
    ('A4_rich_logreg_raw', 'audrich_raw', logreg(0.5), False),
    ('A5_rich_logreg_bal', 'audrich_a2', logreg(0.5, balanced=True), False),
    ('A6_rich_hgb', 'audrich_a2', hgb(200), False),
    ('A7_rich_lgbm', 'audrich_a2', lgbm(200), False),
    ('A8_both_logreg', 'audboth_a2', logreg(0.5), False),
    ('G0_base_hgb', 'G0', hgb(200), False),
    ('G1_std_hgb', 'G1', hgb(200), False),
    ('G2_dyn_hgb', 'G2', hgb(200), False),
    ('G3_phase_hgb', 'G3', hgb(200), False),
    ('G4_alldyn_hgb400', 'G4', hgb(400), False),
    ('G4_alldyn_hgb200', 'G4', hgb(200), False),
    ('G0_base_hgb400', 'G0', hgb(400), False),
    ('G5_dynonly_hgb', 'G5', hgb(200), False),
    ('G2_dyn_hgb_bal', 'G2', hgb(200, balanced=True), False),
    ('G0_base_lgbm', 'G0', lgbm(200), False),
    ('G2_dyn_lgbm', 'G2', lgbm(200), False),
    ('B0_bs_hgb', 'B0', hgb(200), True),
    ('B1_bs_ext_hgb', 'B1', hgb(200), True),
]

results, probs_store = {}, {}
for name, key, fn, dropnan in CELLS:
    ok = bs_ok if dropnan else np.ones(len(tr['y']), bool)
    dev = np.zeros((len(tr['y']), len(LABELS)))
    fold_acc = []
    for tri, tei in folds:
        dev[tei] = fn(F['train'][key][tri[ok[tri]]], tr['y'][tri[ok[tri]]],
                      F['train'][key][tei])
        m = ok[tei]
        fold_acc.append(acc(dev[tei][m], tr['y'][tei][m]))
    val = fn(F['train'][key][ok], tr['y'][ok], F['val'][key])
    r = dict(dim=int(F['train'][key].shape[1]),
             dev=acc(dev[ok], tr['y'][ok]), dev_fold_mean=float(np.mean(fold_acc)),
             dev_fold_sd=float(np.std(fold_acc)),
             val_consumed=acc(val, va['y']),
             per_class_dev=per_class(dev[ok], tr['y'][ok]),
             per_class_val=per_class(val, va['y']))
    results[name] = r
    probs_store[name + '_dev'] = dev
    probs_store[name + '_val'] = val
    print(name, 'dev', round(100 * r['dev'], 2), '+-', round(100 * r['dev_fold_sd'], 2),
          'val*', round(100 * r['val_consumed'], 2),
          'FEARdev', round(100 * r['per_class_dev']['FEAR'][0] /
                           r['per_class_dev']['FEAR'][1], 1),
          f'{time.time()-t0:.0f}s', flush=True)


def fuse(pf, pa, w=0.5, fear_bias=0.0):
    out = w * np.log(np.maximum(pf, 1e-6)) + (1 - w) * np.log(np.maximum(pa, 1e-6))
    out[:, LABELS.index('FEAR')] += fear_bias
    return out


aud_cells = [c[0] for c in CELLS if c[0].startswith('A')]
face_cells = [c[0] for c in CELLS if c[0][0] in 'GB']
best_aud = max(aud_cells, key=lambda c: results[c]['dev'])
best_face = max([c for c in face_cells if c.startswith('G')],
                key=lambda c: results[c]['dev'])
print('best audio by dev', best_aud, 'best GNM face by dev', best_face, flush=True)

combos = {
    'baseline_G0_A0': ('G0_base_hgb', 'A0_base33_logreg'),
    'new_audio_only': ('G0_base_hgb', best_aud),
    'new_face_only': (best_face, 'A0_base33_logreg'),
    'both_new': (best_face, best_aud),
    'blendshape_best_audio': ('B1_bs_ext_hgb', best_aud),
    'both_new_logreg_audio': (best_face, 'A8_both_logreg'),
    'g2_a7': ('G2_dyn_hgb', best_aud),
}
fusion = {}
for cname, (fc, ac) in combos.items():
    d = fuse(probs_store[fc + '_dev'], probs_store[ac + '_dev'])
    v = fuse(probs_store[fc + '_val'], probs_store[ac + '_val'])
    mask = bs_ok if fc.startswith('B') else np.ones(len(tr['y']), bool)
    fusion[cname] = dict(face=fc, audio=ac,
                         face_dev=results[fc]['dev'], audio_dev=results[ac]['dev'],
                         fused_dev=acc(d[mask], tr['y'][mask]),
                         fused_val_consumed=acc(v, va['y']),
                         per_class_dev=per_class(d[mask], tr['y'][mask]),
                         per_class_val=per_class(v, va['y']))
    print('FUSED', cname, fc, '+', ac, 'dev',
          round(100 * fusion[cname]['fused_dev'], 2), 'val*',
          round(100 * fusion[cname]['fused_val_consumed'], 2),
          'FEARdev', round(100 * fusion[cname]['per_class_dev']['FEAR'][0] /
                           fusion[cname]['per_class_dev']['FEAR'][1], 1), flush=True)

# dev-only sweeps on both_new
fc, ac = combos['both_new']
sweeps = {'w': {}, 'fear_bias': {}}
for w in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
    d = fuse(probs_store[fc + '_dev'], probs_store[ac + '_dev'], w=w)
    sweeps['w'][str(w)] = acc(d, tr['y'])
for b in [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]:
    d = fuse(probs_store[fc + '_dev'], probs_store[ac + '_dev'], fear_bias=b)
    pc = per_class(d, tr['y'])
    sweeps['fear_bias'][str(b)] = dict(
        dev=acc(d, tr['y']),
        fear_recall_dev=pc['FEAR'][0] / pc['FEAR'][1])
print('sweeps', json.dumps(sweeps), flush=True)

out = dict(protocol='dev=5fold actor CV in 1001-1080 (selection); '
                    'val_consumed=1081-1091 secondary, consumed in pair1',
           best_audio_by_dev=best_aud, best_face_by_dev=best_face,
           cells=results, fusion=fusion, sweeps=sweeps)
json.dump(out, open(ROOT / 'phase2_pair2_results.json', 'w'), indent=1)
np.savez_compressed(ROOT / 'phase2_pair2_probs.npz', **probs_store)
with open(ROOT / 'phase2_pair2_results.csv', 'w', newline='') as f:
    wcsv = csv.writer(f)
    wcsv.writerow(['cell', 'dim', 'dev', 'dev_fold_sd', 'val_consumed',
                   'fear_recall_dev', 'fear_recall_val_consumed'])
    for k, r in results.items():
        wcsv.writerow([k, r['dim'], round(100 * r['dev'], 2),
                       round(100 * r['dev_fold_sd'], 2),
                       round(100 * r['val_consumed'], 2),
                       round(100 * r['per_class_dev']['FEAR'][0] /
                             r['per_class_dev']['FEAR'][1], 1),
                       round(100 * r['per_class_val']['FEAR'][0] /
                             r['per_class_val']['FEAR'][1], 1)])
    for k, r in fusion.items():
        wcsv.writerow(['FUSED_' + k, '', round(100 * r['fused_dev'], 2), '',
                       round(100 * r['fused_val_consumed'], 2),
                       round(100 * r['per_class_dev']['FEAR'][0] /
                             r['per_class_dev']['FEAR'][1], 1),
                       round(100 * r['per_class_val']['FEAR'][0] /
                             r['per_class_val']['FEAR'][1], 1)])
print('DONE wall', round(time.time() - t0, 1), 's')
