"""Zero-enrollment B variants (Phase 1 follow-up, 2026-12-27).

Phase 1 arm B fitted per-actor identity from that actor's NEUTRAL
clips, so its "population" numbers consume enrollment information.
This script asks how much of B's gain survives with identity fitted
from the test clip alone. Pre-registered variants (fixed before
seeing results; lambda/subset/classifier/protocol identical to
harness/representation_audit.py, no per-variant tuning):

  B_self    identity fitted on ALL frames of the clip itself
            (clip-shared identity + per-frame expression). Risk,
            quantified below: identity absorbs the clip's mean
            expression, shrinking the mean feature block.
  B_head    identity fitted on the first 10 frames of the clip
            (cache has no fps; ~first quarter of a typical clip,
            onset frames are usually nearer neutral).
  B_calm    identity fitted on the lowest-motion quartile of frames
            (min 8; motion = mean landmark displacement to the next
            frame), a neutral-proxy selection with no labels.
  *_openxr  each variant -> official OpenXR Mapper 68.

Reference arms B0/B1/B/B_openxr are re-evaluated from the Phase 1
cached features in the same run, so reproduction is checked, not
assumed. Identity coefficients never leave this process: only
aggregate metrics (incl. mean-block norm by emotion, the absorption
diagnostic) are written. Per-clip features stay on the dev host.

Solver math is SolverV2 from representation_audit.py, batched across
clips with a per-frame beta so per-clip identity fitting is feasible
(7,794 clips x 3 variants). Equivalence: same lambdas
(expr 3e-3, id 1e-3, expr-during-idfit 1e-2), same 60 head identity
dims, same 3 identity rounds, same pose GN.
"""
import argparse, csv, json, pathlib, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy.linalg import solve_triangular

from representation_audit import (LABELS, LAMBDA_EXPR, LAMBDA_ID,
                                  LAMBDA_EXPR_IDFIT, ID_DIMS, SolverV2,
                                  Mapper, clip_feats, load_corpus,
                                  calibrate, actor_scale, audio_norm)

HEAD_FRAMES = 10
CALM_FRACTION = 0.25
CALM_MIN = 8
MAX_BATCH_FRAMES = 2048
VARIANTS = ['B_self', 'B_head', 'B_calm']
NEW_ARMS = VARIANTS + [v + '_openxr' for v in VARIANTS]
REF_ARMS = ['B0', 'B1', 'B', 'B_openxr']


# ---------------------------------------------------------- batched solver
class BatchedSolver(SolverV2):
    def solve_batched(self, lm, var, beta_frames, lam=LAMBDA_EXPR,
                      iters=3, return_pose=False):
        """lm (N,729,2), beta_frames (N,60) per-frame identity.
        Same math as SolverV2.solve_frames with per-frame base."""
        y = lm.astype(np.float64)
        N = len(y)
        w = 1.0 / (var.reshape(N, -1).astype(np.float64) + 1.0)
        w = w / w.mean(1, keepdims=True)
        base = self.T[None] + (beta_frames @ self.I_flat).reshape(N, 729, 3)
        c = np.zeros((N, 350))
        R = np.tile(np.eye(3), (N, 1, 1))
        s = y.std(axis=(1, 2)) / np.maximum(
            base[:, :, :2].std(axis=(1, 2)), 1e-9)
        t = y.mean(1) - s[:, None] * (base[:, :, :2].mean(1) * [1, -1])
        chol = self.chol[lam]
        y_m = np.zeros((N, 729, 2))
        for _ in range(iters):
            V = base + (c @ self.E_flat).reshape(N, 729, 3)
            R, s, t = self._pose_gn(V, y, w, R, s, t)
            RV = np.einsum('nij,nkj->nki', R, V)
            cam = np.empty((N, 729, 3))
            cam[:, :, 0] = (y[:, :, 0] - t[:, None, 0]) / s[:, None]
            cam[:, :, 1] = -(y[:, :, 1] - t[:, None, 1]) / s[:, None]
            cam[:, :, 2] = RV[:, :, 2]
            y_m = np.einsum('nji,nkj->nki', R, cam)[:, :, :2]
            resid = y_m.reshape(N, -1) - base[:, :, :2].reshape(N, -1)
            w2 = np.repeat(w, 2, axis=1)
            rhs = (resid * w2) @ self.A_E
            c = solve_triangular(
                chol.T, solve_triangular(chol, rhs.T, lower=True),
                lower=False).T
        V = base + (c @ self.E_flat).reshape(N, 729, 3)
        RV = np.einsum('nij,nkj->nki', R, V)
        proj = s[:, None, None] * RV[:, :, :2] * [1, -1] + t[:, None, :]
        reproj = np.linalg.norm(proj - y, axis=2).mean(1)
        full = np.zeros((N, 383)); full[:, self.free] = c
        if return_pose:
            return full, reproj, y_m, w
        return full, reproj

    def fit_identity_groups(self, lm, var, group_id, n_groups, rounds=3):
        """Shared identity per group (clip subset). Returns beta
        (n_groups,60), internal use only. Same update as
        SolverV2.fit_identity, grouped."""
        beta = np.zeros((n_groups, ID_DIMS))
        counts = np.bincount(group_id, minlength=n_groups).astype(float)
        for _ in range(rounds):
            full, _, y_m, w = self.solve_batched(
                lm, var, beta[group_id], lam=LAMBDA_EXPR_IDFIT,
                return_pose=True)
            c = full[:, self.free]
            resid = (y_m.reshape(len(lm), -1) - self.T_xy
                     - c @ self.A_E.T)
            w2 = np.repeat(w, 2, axis=1)
            # per-group rhs: A_I^T @ sum_g(w2*resid)
            agg = np.zeros((n_groups, resid.shape[1]))
            np.add.at(agg, group_id, resid * w2)
            rhs = agg @ self.A_I
            wbar = np.zeros((n_groups, w2.shape[1]))
            np.add.at(wbar, group_id, w2)
            wbar = wbar / counts[:, None]
            G = np.einsum('ki,gk,kj->gij', self.A_I,
                          wbar * counts[:, None], self.A_I)
            G += LAMBDA_ID * np.eye(ID_DIMS)[None]
            beta = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
        return beta


def variant_frame_mask(lm, variant):
    n = len(lm)
    if variant == 'B_self':
        return np.ones(n, bool)
    if variant == 'B_head':
        m = np.zeros(n, bool); m[:min(HEAD_FRAMES, n)] = True
        return m
    if variant == 'B_calm':
        if n == 1:
            return np.ones(n, bool)
        disp = np.linalg.norm(np.diff(lm.astype(np.float64), axis=0),
                              axis=2).mean(1)
        motion = np.concatenate([disp, disp[-1:]])
        k = max(CALM_MIN, int(np.ceil(CALM_FRACTION * n)))
        idx = np.argsort(motion)[:min(k, n)]
        m = np.zeros(n, bool); m[idx] = True
        return m
    raise ValueError(variant)


def extract(root, out, corpus, limit=None, shard=None):
    rows, dirs = load_corpus(root, corpus)
    if limit:
        rows = rows[:limit]
    if shard is not None:
        si, sn = shard
        rows = [r for k, r in enumerate(rows) if k % sn == si]
    solver = BatchedSolver(root)
    mapper = Mapper(root / 'openxr_mapper' / 'model.tflite')
    print(corpus, len(rows), 'clips', flush=True)
    feats = {a: [None] * len(rows) for a in NEW_ARMS}
    reproj = {v: [] for v in VARIANTS}
    coeff_rms = {v: [] for v in VARIANTS}
    openxr_stats = {v: [] for v in VARIANTS}
    t0 = time.time()
    # process clips in batches bounded by total frames
    i = 0
    while i < len(rows):
        batch, total = [], 0
        while i < len(rows) and total < MAX_BATCH_FRAMES:
            d = np.load(dirs['lm'] / (rows[i]['stem'] + '.npz'))
            batch.append((i, d['lm'], d['var']))
            total += len(d['lm']); i += 1
        lm_all = np.concatenate([b[1] for b in batch])
        var_all = np.concatenate([b[2] for b in batch])
        bounds = np.concatenate([[0], np.cumsum([len(b[1])
                                                 for b in batch])])
        clip_of_frame = np.repeat(np.arange(len(batch)),
                                  np.diff(bounds))
        for v in VARIANTS:
            # identity from variant subset frames, per clip
            sub_idx, sub_group = [], []
            for j, (_, lm, _) in enumerate(batch):
                m = variant_frame_mask(lm, v)
                sub_idx.append(bounds[j] + np.where(m)[0])
                sub_group.append(np.full(m.sum(), j))
            sub_idx = np.concatenate(sub_idx)
            sub_group = np.concatenate(sub_group)
            beta = solver.fit_identity_groups(
                lm_all[sub_idx], var_all[sub_idx], sub_group, len(batch))
            coeffs, rp = solver.solve_batched(
                lm_all, var_all, beta[clip_of_frame])
            for j, (ci, _, _) in enumerate(batch):
                lo, hi = bounds[j], bounds[j + 1]
                seq = coeffs[lo:hi]
                feats[v][ci] = clip_feats(seq, peak_abs=True)
                reproj[v].append(float(rp[lo:hi].mean()))
                coeff_rms[v].append(float(np.sqrt((seq ** 2).mean())))
                ox = mapper(seq)
                feats[v + '_openxr'][ci] = clip_feats(
                    ox.astype(np.float64), peak_abs=False)
                openxr_stats[v].append([float(ox.mean()), float(ox.std()),
                                        float(ox.max())])
        print(corpus, 'clips', i, '/', len(rows),
              f'{time.time() - t0:.0f}s', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    suffix = '_smoke' if limit else (
        f'_shard{shard[0]}of{shard[1]}' if shard else '')
    np.savez_compressed(
        out / f'feats_zero_{corpus}{suffix}.npz',
        **{a: np.array(feats[a]) for a in NEW_ARMS},
        actor=np.array([r['actor'] for r in rows]),
        emotion=np.array([r['emotion'] for r in rows]),
        split=np.array([r['split'] for r in rows]),
        clip_file=np.array([r['file'] for r in rows]))
    summary = dict(corpus=corpus, clips=len(rows),
                   reproj_px={k: float(np.mean(v))
                              for k, v in reproj.items()},
                   coeff_rms={k: float(np.mean(v))
                              for k, v in coeff_rms.items()},
                   openxr_mean_std_max={k: np.mean(v, 0).tolist()
                                        for k, v in openxr_stats.items()},
                   head_frames=HEAD_FRAMES, calm_fraction=CALM_FRACTION,
                   calm_min=CALM_MIN, wall_s=time.time() - t0)
    json.dump(summary, open(out / f'extract_zero_{corpus}{suffix}.json',
                            'w'), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    return summary


# ---------------------------------------------------------------- eval
def evaluate(root, out, ref_out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    def load(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    cre = load(ref_out / 'feats_cremad.npz')
    rav = load(ref_out / 'feats_ravdess.npz')
    for corpus_d, corpus in [(cre, 'cremad'), (rav, 'ravdess')]:
        z = load(out / f'feats_zero_{corpus}.npz')
        assert (z['clip_file'] == corpus_d['clip_file']).all(), corpus
        for a in NEW_ARMS:
            corpus_d[a] = z[a]
    aud_rich = {r['file']: r['x'] for r in
                json.load(open(root / 'phase2' / 'audio_rich.json'))}
    aud33_cre = {r['file']: r['x'] for r in
                 json.load(open(root / 'phase2' / 'audio.json'))}
    aud33_rav = {r['file']: r['x'] for r in
                 json.load(open(root / 'fixtures' / 'ravdess_audio.json'))}
    cre['audio_rich'] = np.array([aud_rich[f] for f in cre['clip_file']],
                                 dtype=np.float64)
    cre['audio33'] = np.array([aud33_cre[f] for f in cre['clip_file']],
                              dtype=np.float64)
    rav['audio33'] = np.array([aud33_rav[f] for f in rav['clip_file']],
                              dtype=np.float64)

    ARM_DIMS = {'B0': 52, 'B1': 383, 'B': 383, 'B_openxr': 68}
    for v in VARIANTS:
        ARM_DIMS[v] = 383; ARM_DIMS[v + '_openxr'] = 68
    ARMS = REF_ARMS + NEW_ARMS

    def prep(X, y, actors, dim, enrolled):
        X = X[:, :2 * dim]
        if enrolled:
            X = actor_scale(calibrate(X, y, actors, dim), y, actors)
        return X

    def to_probs(clf, Xte):
        p = clf.predict_proba(Xte)
        o = np.zeros((len(Xte), len(LABELS)))
        for j, c in enumerate(clf.classes_):
            o[:, LABELS.index(c)] = p[:, j]
        return o

    def hgb(Xtr, ytr, Xte):
        sel = np.argsort(-np.nanvar(Xtr, 0))[:min(200, Xtr.shape[1])]
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15)
        clf.fit(np.nan_to_num(Xtr[:, sel]), ytr)
        return to_probs(clf, np.nan_to_num(Xte[:, sel]))

    def logreg(Xtr, ytr, Xte):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=0.5))
        clf.fit(np.nan_to_num(Xtr), ytr)
        return to_probs(clf, np.nan_to_num(Xte))

    def acc(p, y):
        return float((np.array(LABELS)[p.argmax(1)] == y).mean())

    def fuse(pf, pa):
        return 0.5 * np.log(np.maximum(pf, 1e-6)) \
            + 0.5 * np.log(np.maximum(pa, 1e-6))

    def neu_stats(p, y):
        pred = np.array(LABELS)[p.argmax(1)]
        neu = y == 'NEUTRAL'
        return dict(neutral_recall=float((pred[neu] == 'NEUTRAL').mean()),
                    neutral_false_alarm_rate=float(
                        (pred[~neu] == 'NEUTRAL').mean()))

    tr_mask = cre['split'] == 'train'
    va_mask = cre['split'] == 'val'
    ytr, yva = cre['emotion'][tr_mask], cre['emotion'][va_mask]
    act_tr, act_va = cre['actor'][tr_mask], cre['actor'][va_mask]
    folds = list(GroupKFold(5).split(np.zeros(len(ytr)), ytr, act_tr))
    results = {'protocol': dict(
        cremad_train_clips=int(tr_mask.sum()),
        cremad_valstar_clips=int(va_mask.sum()),
        ravdess_clips=len(rav['emotion']),
        lambda_expr=LAMBDA_EXPR, lambda_id=LAMBDA_ID,
        lambda_expr_idfit=LAMBDA_EXPR_IDFIT, id_dims=ID_DIMS,
        head_frames=HEAD_FRAMES, calm_fraction=CALM_FRACTION,
        calm_min=CALM_MIN)}
    rows_csv = []

    # absorption diagnostic: mean/peak block norm by emotion (train pool)
    for arm in ['B'] + VARIANTS:
        X = cre[arm][tr_mask]
        results[f'absorb_{arm}'] = {
            emo: dict(
                mean_norm=float(np.linalg.norm(
                    X[ytr == emo, :383], axis=1).mean()),
                peak_norm=float(np.linalg.norm(
                    X[ytr == emo, 383:766], axis=1).mean()))
            for emo in LABELS}

    for enrolled in (False, True):
        cond = 'enrolled' if enrolled else 'population'
        Xa_tr = cre['audio_rich'][tr_mask]
        Xa_va = cre['audio_rich'][va_mask]
        if enrolled:
            Xa_tr = audio_norm(Xa_tr, ytr, act_tr)
            Xa_va = audio_norm(Xa_va, yva, act_va)
        aud_dev = np.zeros((len(ytr), 6))
        for tri, tei in folds:
            aud_dev[tei] = logreg(Xa_tr[tri], ytr[tri], Xa_tr[tei])
        aud_val = logreg(Xa_tr, ytr, Xa_va)
        results[f'audio_{cond}'] = dict(
            dev=acc(aud_dev, ytr), valstar=acc(aud_val, yva))
        for arm in ARMS:
            dim = ARM_DIMS[arm]
            Xtr = prep(cre[arm][tr_mask], ytr, act_tr, dim, enrolled)
            Xva = prep(cre[arm][va_mask], yva, act_va, dim, enrolled)
            ok = ~np.isnan(Xtr[:, 0])
            dev = np.zeros((len(ytr), 6))
            for tri, tei in folds:
                dev[tei] = hgb(Xtr[tri][ok[tri]], ytr[tri][ok[tri]],
                               Xtr[tei])
            val = hgb(Xtr[ok], ytr[ok], Xva)
            r = dict(
                face_dev=acc(dev[ok], ytr[ok]), face_valstar=acc(val, yva),
                fused_dev=acc(fuse(dev, aud_dev)[ok], ytr[ok]),
                fused_valstar=acc(fuse(val, aud_val), yva),
                **{f'dev_{k}': v for k, v in
                   neu_stats(dev[ok], ytr[ok]).items()},
                **{f'valstar_{k}': v for k, v in
                   neu_stats(val, yva).items()})
            results[f'{arm}_{cond}'] = r
            rows_csv.append([arm, cond] + [round(100 * r[k], 2) for k in
                            ['face_dev', 'face_valstar', 'fused_dev',
                             'fused_valstar']])
            print(arm, cond, {k: round(v, 4) for k, v in r.items()},
                  flush=True)
        if not enrolled:
            for arm in NEW_ARMS:
                dim = ARM_DIMS[arm]
                Xtr = cre[arm][tr_mask][:, :3 * dim]
                Xva = cre[arm][va_mask][:, :3 * dim]
                ok = ~np.isnan(Xtr[:, 0])
                dev = np.zeros((len(ytr), 6))
                for tri, tei in folds:
                    dev[tei] = hgb(Xtr[tri][ok[tri]], ytr[tri][ok[tri]],
                                   Xtr[tei])
                val = hgb(Xtr[ok], ytr[ok], Xva)
                results[f'{arm}_population_dyn'] = dict(
                    face_dev=acc(dev[ok], ytr[ok]),
                    face_valstar=acc(val, yva),
                    fused_dev=acc(fuse(dev, aud_dev)[ok], ytr[ok]),
                    fused_valstar=acc(fuse(val, aud_val), yva))
                print(arm, 'dyn', results[f'{arm}_population_dyn'],
                      flush=True)

    for enrolled in (False, True):
        cond = 'enrolled' if enrolled else 'population'
        Aa_tr, Aa_va, Aa_r = (cre['audio33'][tr_mask],
                              cre['audio33'][va_mask], rav['audio33'])
        if enrolled:
            Aa_tr = audio_norm(Aa_tr, ytr, act_tr)
            Aa_va = audio_norm(Aa_va, yva, act_va)
            Aa_r = audio_norm(Aa_r, rav['emotion'], rav['actor'])
        pa_cr = logreg(Aa_tr, ytr, Aa_r)
        pa_rc = logreg(Aa_r, rav['emotion'], Aa_va)
        results[f'xcorpus_audio33_{cond}'] = dict(
            cre_to_rav=acc(pa_cr, rav['emotion']),
            rav_to_cre=acc(pa_rc, yva))
        for arm in ARMS:
            dim = ARM_DIMS[arm]
            Xc_tr = prep(cre[arm][tr_mask], ytr, act_tr, dim, enrolled)
            Xc_va = prep(cre[arm][va_mask], yva, act_va, dim, enrolled)
            Xr = prep(rav[arm], rav['emotion'], rav['actor'], dim,
                      enrolled)
            okc = ~np.isnan(Xc_tr[:, 0]); okr = ~np.isnan(Xr[:, 0])
            p_cr = hgb(Xc_tr[okc], ytr[okc], Xr)
            p_rc = hgb(Xr[okr], rav['emotion'][okr], Xc_va)
            r = dict(
                cre_to_rav_face=acc(p_cr, rav['emotion']),
                cre_to_rav_fused=acc(fuse(p_cr, pa_cr), rav['emotion']),
                rav_to_cre_face=acc(p_rc, yva),
                rav_to_cre_fused=acc(fuse(p_rc, pa_rc), yva))
            results[f'xcorpus_{arm}_{cond}'] = r
            print('xcorpus', arm, cond,
                  {k: round(v, 4) for k, v in r.items()}, flush=True)

    for arm in ARMS:
        dim = ARM_DIMS[arm]
        X = cre[arm][tr_mask][:, :2 * dim]
        ok = ~np.isnan(X[:, 0])
        for subset, mask in [('all', np.ones(len(ytr), bool)),
                             ('neutral', ytr == 'NEUTRAL')]:
            m = mask & ok
            Xs, ys = X[m], act_tr[m]
            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            correct = 0
            for tri, tei in skf.split(Xs, ys):
                sel = np.argsort(-np.nanvar(Xs[tri], 0))[:min(200, Xs.shape[1])]
                clf = HistGradientBoostingClassifier(
                    max_iter=150, learning_rate=0.08, max_leaf_nodes=15)
                clf.fit(np.nan_to_num(Xs[tri][:, sel]), ys[tri])
                correct += int((clf.predict(
                    np.nan_to_num(Xs[tei][:, sel])) == ys[tei]).sum())
            results[f'probe_{arm}_{subset}'] = dict(
                top1=correct / len(ys), n=int(len(ys)),
                actors=int(len(set(ys))), chance=1.0 / len(set(ys)))
            print('probe', arm, subset, results[f'probe_{arm}_{subset}'],
                  flush=True)

    json.dump(results, open(out / 'metrics_zero.json', 'w'), indent=1)
    with open(out / 'metrics_zero.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arm', 'condition', 'face_dev', 'face_valstar',
                    'fused_dev', 'fused_valstar'])
        w.writerows(rows_csv)
    make_plot(results, out)
    print('EVAL DONE', flush=True)
    return results


def make_plot(results, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms = ['B0', 'B1', 'B_self', 'B_head', 'B_calm', 'B',
            'B_self_openxr', 'B_head_openxr', 'B_calm_openxr', 'B_openxr']
    labels = ['B0', 'B1', 'B_self', 'B_head', 'B_calm', 'B(enr-id)',
              'self>OX', 'head>OX', 'calm>OX', 'B>OX']
    fig, axes = plt.subplots(1, 2, figsize=(15, 5),
                             gridspec_kw={'width_ratios': [2.2, 1]})
    x = np.arange(len(arms)); wd = 0.2
    for i, (key, lab) in enumerate([
            ('face_dev', 'face dev (pop)'),
            ('face_valstar', 'face val* (pop)'),
            ('fused_dev', 'fused dev (pop)'),
            ('fused_valstar', 'fused val* (pop)')]):
        vals = [100 * results[f'{a}_population'][key] for a in arms]
        axes[0].bar(x + (i - 1.5) * wd, vals, wd, label=lab)
        for xi, v in zip(x + (i - 1.5) * wd, vals):
            axes[0].text(xi, v + 0.7, f'{v:.0f}', ha='center', fontsize=7)
    axes[0].axvline(5.5, color='k', ls=':', alpha=0.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8,
                                                  rotation=20)
    axes[0].set_ylabel('accuracy %'); axes[0].set_ylim(0, 100)
    axes[0].set_title('Zero-enrollment B variants, population, CREMA-D\n'
                      'dev = 5-fold actor CV, val* = consumed actors; '
                      'B(enr-id) = neutral-clip identity (Phase 1)')
    axes[0].legend(fontsize=8); axes[0].grid(axis='y', alpha=0.3)
    probe = [100 * results[f'probe_{a}_all']['top1'] for a in arms]
    chance = 100 * results['probe_B0_all']['chance']
    axes[1].bar(x, probe, 0.55, color='darkred')
    axes[1].axhline(chance, color='k', ls='--',
                    label=f'chance {chance:.2f}%')
    for xi, v in zip(x, probe):
        axes[1].text(xi, v + 0.7, f'{v:.0f}', ha='center', fontsize=7)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8,
                                                  rotation=20)
    axes[1].set_ylabel('actor-ID top-1 %')
    axes[1].set_title('Identity probe (lower = more disentangled)')
    axes[1].legend(fontsize=8); axes[1].grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'representation_audit_zero_enroll.png', dpi=150)
    print('plot', out / 'representation_audit_zero_enroll.png', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='.')
    ap.add_argument('--out', default='representation_audit_out')
    ap.add_argument('--ref-out', default='representation_audit_out')
    ap.add_argument('--stage', default='all',
                    choices=['extract', 'eval', 'all', 'smoke', 'merge'])
    ap.add_argument('--shard', default=None,
                    help='i/n: extract every n-th clip starting at i')
    ap.add_argument('--corpus', default=None,
                    choices=['cremad', 'ravdess'])
    args = ap.parse_args()
    root = pathlib.Path(args.data_root)
    out = pathlib.Path(args.out)
    shard = None
    if args.shard:
        si, sn = args.shard.split('/')
        shard = (int(si), int(sn))
    if args.stage == 'smoke':
        extract(root, out, 'cremad', limit=24)
        return
    if args.stage in ('extract', 'all'):
        for corpus in ([args.corpus] if args.corpus
                       else ('cremad', 'ravdess')):
            extract(root, out, corpus, shard=shard)
    if args.stage == 'merge':
        merge_shards(root, out, shard[1])
    if args.stage in ('eval', 'all'):
        evaluate(root, out, pathlib.Path(args.ref_out))


def merge_shards(root, out, n_shards):
    """Combine shard extracts into feats_zero_<corpus>.npz in
    load_corpus order; summaries clip-weighted."""
    for corpus in ('cremad', 'ravdess'):
        rows, _ = load_corpus(root, corpus)
        order = {r['file']: k for k, r in enumerate(rows)}
        parts = []
        for si in range(n_shards):
            z = np.load(out / f'feats_zero_{corpus}_shard{si}of{n_shards}.npz',
                        allow_pickle=True)
            parts.append({k: z[k] for k in z.files})
        files = np.concatenate([p['clip_file'] for p in parts])
        idx = np.argsort([order[f] for f in files])
        assert len(files) == len(rows) and len(set(files)) == len(rows)
        merged = {}
        for k in parts[0]:
            merged[k] = np.concatenate([p[k] for p in parts])[idx]
        assert (merged['clip_file']
                == np.array([r['file'] for r in rows])).all()
        np.savez_compressed(out / f'feats_zero_{corpus}.npz', **merged)
        sums = [json.load(open(
            out / f'extract_zero_{corpus}_shard{si}of{n_shards}.json'))
            for si in range(n_shards)]
        n = sum(s['clips'] for s in sums)
        summary = dict(
            corpus=corpus, clips=n, shards=n_shards,
            reproj_px={v: sum(s['reproj_px'][v] * s['clips']
                              for s in sums) / n for v in VARIANTS},
            coeff_rms={v: sum(s['coeff_rms'][v] * s['clips']
                              for s in sums) / n for v in VARIANTS},
            openxr_mean_std_max={
                v: (sum(np.array(s['openxr_mean_std_max'][v]) * s['clips']
                        for s in sums) / n).tolist() for v in VARIANTS},
            head_frames=HEAD_FRAMES, calm_fraction=CALM_FRACTION,
            calm_min=CALM_MIN,
            wall_s=max(s['wall_s'] for s in sums))
        json.dump(summary, open(out / f'extract_zero_{corpus}.json', 'w'),
                  indent=1)
        print(corpus, 'merged', n, 'clips', flush=True)


if __name__ == '__main__':
    main()
