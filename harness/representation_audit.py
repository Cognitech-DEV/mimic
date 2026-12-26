"""Phase 1 representation audit (docs/research-direction.md, 2026-12-26).

Arms, identical protocol/classifier budget, only the face
representation moves:
  B0        MediaPipe 52 blendshapes (cached clip mean/peak/std)
  B1        phase-1 ALS 383 PCA, mean identity, ridge=30 (cached)
  A         B1 -> official OpenXR Mapper 68
  B1r       re-solved mean-identity, correctly scaled ridge (below)
  A2        B1r -> OpenXR Mapper 68
  B         solver v2: per-actor shared identity + weak-perspective
            full-rotation pose -> 383 PCA
  B_openxr  B -> OpenXR Mapper 68
  ablations on B: eye-only / lower-only / top25-per-region / trunc250

Pre-registered solver parameters (fixed before seeing results, not
tuned on any split): identity = head_000..head_059 (60 dims; eye and
teeth identity fixed at mean, unobservable from 2D landmarks);
lambda_expr = 3e-3, lambda_id = 1e-3, lambda_expr during identity
fitting = 1e-2 (neutral assumption: morphology goes to identity).
These were calibrated before the audit run by held-out-landmark
reprojection on train-pool actors only (fit on 80% of landmarks,
score the other 20%; no emotion labels involved): lambda_expr grid
3e-5..3e-2 minimised held-out reprojection at 3e-3 (5.43 px vs
8.64 px at 3e-5); identity fitting cut held-out reprojection from
6.58 px (mean identity) to 4.37 px, flat for lambda_id <= 1e-3,
chosen 1e-3 for prior-plausible beta scale (RMS ~1.5). Phase 1
used ridge=30 against Gram diagonals of order 1e-7..1e-3, i.e.
coefficients shrunk to RMS ~7e-6 instead of PCA units (-3..3); B1/A
keep that as the phase-1 record, B1r/A2 isolate the scale error.

Identity is estimated per actor from that actor's NEUTRAL clips only,
frozen, and never written to any output file. Expression is per frame.
Pose: weak perspective, full 3D rotation (head joint only; neck/eye
joints and skinning ignored), Gauss-Newton. Expression design uses
the model-space xy basis (z-components enter via pose/depth only) --
a stated approximation, checked by reprojection error vs B1.

Protocol: CREMA-D train actors 1001-1080, 5-fold actor-grouped CV =
dev; actors 1081-1091 = val* (consumed in phase 2, labelled as such).
Cross-corpus: CREMA-D train -> RAVDESS and RAVDESS -> CREMA-D val*,
common 6 classes (RAVDESS calm/surprised excluded). Population (no
enrollment) is primary; enrolled (per-actor neutral mean subtraction
on the mean block + actor_scale, neutral clips only, leave-one-out
for neutral clips) is secondary. Audio frozen: rich functionals
(161-d) in-corpus, 33-d functionals cross-corpus (only common set);
logreg audio, log-linear fusion w=0.5. Face classifier frozen:
HistGradientBoosting(150 iter, lr 0.08, 15 leaves, top-200 variance
features selected inside each training fold). Features: clip
mean+peak (peak = max abs for PCA arms, max for blendshape/OpenXR
arms whose values are >=0 by construction... OpenXR peak uses max;
PCA peak uses max-abs, matching phase 2). Std block is a secondary
dynamics row. Identity probe: clip features -> actor ID, stratified
5-fold over clips (probe has seen the actors by design), same HGB
config; neutral-only probe as well.

Data layout (relative to --data-root, default cwd = harness dir):
  phase2/{meta.json,audio.json,audio_rich.json,glr_sequence/,
          glr_solved/,mp/}          CREMA-D 7,442 clips
  glr_sequence/, glr_sequence_solved/, mp_ravdess/,
  fixtures/ravdess_audio.json       RAVDESS 480 clips
  glr/{gnm_head.npz,metadata.json}  GNM v4 head + GLR landmark indices
  openxr_mapper/model.tflite        google/gnm-expression-mapper-v4
Raw data and derived per-clip features stay on the dev host; only
aggregate metrics/plots are copied into results/.
"""
import argparse, csv, json, os, pathlib, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy.linalg import solve_triangular

LABELS = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]
LAMBDA_EXPR = 3e-3
LAMBDA_ID = 1e-3
LAMBDA_EXPR_IDFIT = 1e-2
ID_DIMS = 60
REGIONS = {'left_eye': (0, 100), 'right_eye': (100, 200),
           'lower': (200, 350), 'tongue_iris': (350, 383)}


# ---------------------------------------------------------------- solver
class SolverV2:
    def __init__(self, root):
        z = np.load(root / 'glr' / 'gnm_head.npz')
        meta = json.load(open(root / 'glr' / 'metadata.json'))
        idx = np.array(meta['signatures'][0]['tasks'][0]['landmarks']
                       ['landmark_indices'])
        self.expr_names = [str(n) for n in z['expression_names']]
        self.id_names = [str(n) for n in z['identity_names']]
        assert self.id_names[:ID_DIMS] == [f'head_{i:03d}'
                                           for i in range(ID_DIMS)]
        self.free = np.array([not (n.startswith('tongue') or 'iris' in n
                                   or 'pupil' in n)
                              for n in self.expr_names])
        assert self.free.sum() == 350
        self.T = z['template_vertex_positions'][idx].astype(np.float64)
        self.E = z['expression_basis'][self.free][:, idx, :].astype(np.float64)
        self.I = z['vertex_identity_basis'][:ID_DIMS, idx, :].astype(np.float64)
        self.E_flat = self.E.reshape(350, -1)          # (350, 729*3)
        self.I_flat = self.I.reshape(ID_DIMS, -1)
        # model-space xy designs
        self.A_E = self.E[:, :, :2].transpose(1, 2, 0).reshape(-1, 350)
        self.A_I = self.I[:, :, :2].transpose(1, 2, 0).reshape(-1, ID_DIMS)
        self.T_xy = self.T[:, :2].reshape(-1)
        G = self.A_E.T @ self.A_E
        self.chol = {}
        for lam in (LAMBDA_EXPR, LAMBDA_EXPR_IDFIT):
            self.chol[lam] = np.linalg.cholesky(G + lam * np.eye(350))

    def _pose_gn(self, V, y, w, R, s, t, steps=2):
        """Weak-perspective pose: proj = s * P R V + t, P=diag(1,-1) rows.
        Params per frame: omega(3) left perturbation, log s, t(2)."""
        N = len(y)
        for _ in range(steps):
            RV = np.einsum('nij,nkj->nki', R, V)              # (N,729,3)
            proj = s[:, None, None] * RV[:, :, :2] * [1, -1] + t[:, None, :]
            r = (y - proj).reshape(N, -1)                     # (N,1458)
            # d proj / d omega = s * P * (-skew(RV)); rows: [x,y] of
            # -skew(v) = [[0, vz, -vy], [-vz, 0, vx]]; P flips 2nd row
            vx, vy, vz = RV[:, :, 0], RV[:, :, 1], RV[:, :, 2]
            J = np.empty((N, 729, 2, 6))
            J[:, :, 0, 0] = 0;        J[:, :, 0, 1] = vz;     J[:, :, 0, 2] = -vy
            J[:, :, 1, 0] = vz;       J[:, :, 1, 1] = 0;      J[:, :, 1, 2] = -vx
            J[:, :, :, :3] *= s[:, None, None, None]
            J[:, :, 0, 3] = proj[:, :, 0] - t[:, None, 0]
            J[:, :, 1, 3] = proj[:, :, 1] - t[:, None, 1]
            J[:, :, 0, 4] = 1; J[:, :, 0, 5] = 0
            J[:, :, 1, 4] = 0; J[:, :, 1, 5] = 1
            J = J.reshape(N, -1, 6)
            w2 = np.repeat(w, 2, axis=1)
            Jw = J * w2[:, :, None]
            H = np.einsum('nki,nkj->nij', Jw, J) + 1e-9 * np.eye(6)
            g = np.einsum('nki,nk->ni', Jw, r)
            d = np.linalg.solve(H, g[:, :, None])[:, :, 0]
            om = d[:, :3]
            ang = np.linalg.norm(om, axis=1, keepdims=True) + 1e-12
            ax = om / ang
            K = np.zeros((N, 3, 3))
            K[:, 0, 1] = -ax[:, 2]; K[:, 0, 2] = ax[:, 1]
            K[:, 1, 0] = ax[:, 2];  K[:, 1, 2] = -ax[:, 0]
            K[:, 2, 0] = -ax[:, 1]; K[:, 2, 1] = ax[:, 0]
            dR = (np.eye(3) + np.sin(ang)[:, :, None] * K
                  + (1 - np.cos(ang))[:, :, None] * (K @ K))
            R = dR @ R
            s = s * np.exp(d[:, 3])
            t = t + d[:, 4:]
        return R, s, t

    def solve_frames(self, lm, var, beta=None, lam=LAMBDA_EXPR, iters=3,
                     return_pose=False):
        """lm (N,729,2) px, var (N,729,1). Returns coeffs (N,383),
        reproj px per frame; optionally (R,s,t,y_model_xy)."""
        y = lm.astype(np.float64)
        N = len(y)
        w = 1.0 / (var.reshape(N, -1).astype(np.float64) + 1.0)
        w = w / w.mean(1, keepdims=True)
        base = self.T.copy()
        if beta is not None:
            base = base + (beta @ self.I_flat).reshape(729, 3)
        c = np.zeros((N, 350))
        R = np.tile(np.eye(3), (N, 1, 1))
        # init scale/translation from spreads and centroids
        s = (y.std(axis=(1, 2)) / max(base[:, :2].std(), 1e-9))
        t = y.mean(1) - s[:, None] * (base[:, :2].mean(0) * [1, -1])
        chol = self.chol[lam]
        y_m = np.zeros((N, 729, 2))
        for _ in range(iters):
            V = base[None] + (c @ self.E_flat).reshape(N, 729, 3)
            R, s, t = self._pose_gn(V, y, w, R, s, t)
            RV = np.einsum('nij,nkj->nki', R, V)
            cam = np.empty((N, 729, 3))
            cam[:, :, 0] = (y[:, :, 0] - t[:, None, 0]) / s[:, None]
            cam[:, :, 1] = -(y[:, :, 1] - t[:, None, 1]) / s[:, None]
            cam[:, :, 2] = RV[:, :, 2]
            y_m = np.einsum('nji,nkj->nki', R, cam)[:, :, :2]
            resid = (y_m.reshape(N, -1) - base[:, :2].reshape(-1))
            w2 = np.repeat(w, 2, axis=1)
            rhs = (resid * w2) @ self.A_E                     # (N,350)
            c = solve_triangular(
                chol.T, solve_triangular(chol, rhs.T, lower=True),
                lower=False).T
        V = base[None] + (c @ self.E_flat).reshape(N, 729, 3)
        RV = np.einsum('nij,nkj->nki', R, V)
        proj = s[:, None, None] * RV[:, :, :2] * [1, -1] + t[:, None, :]
        reproj = np.linalg.norm(proj - y, axis=2).mean(1)
        full = np.zeros((N, 383)); full[:, self.free] = c
        if return_pose:
            return full, reproj, R, s, t, y_m, w
        return full, reproj

    def fit_identity(self, lm, var, rounds=3):
        """Shared identity from neutral frames; beta never leaves here
        except as solver input. Returns beta (internal use only)."""
        beta = np.zeros(ID_DIMS)
        for _ in range(rounds):
            full, _, R, s, t, y_m, w = self.solve_frames(
                lm, var, beta=beta, lam=LAMBDA_EXPR_IDFIT,
                return_pose=True)
            c = full[:, self.free]
            resid = (y_m.reshape(len(lm), -1) - self.T_xy
                     - c @ self.A_E.T)
            w2 = np.repeat(w, 2, axis=1)
            rhs = self.A_I.T @ (resid * w2).sum(0)
            wbar = w2.mean(0)
            G = (self.A_I * wbar[:, None]).T @ self.A_I * len(lm)
            beta = np.linalg.solve(G + LAMBDA_ID * np.eye(ID_DIMS), rhs)
        return beta


class Mapper:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=str(path), num_threads=2)
        self.it.allocate_tensors()
        self.ii = self.it.get_input_details()[0]['index']
        self.oi = self.it.get_output_details()[0]['index']

    def __call__(self, coeffs):
        out = np.empty((len(coeffs), 68), np.float32)
        for i in range(len(coeffs)):
            self.it.set_tensor(self.ii,
                               coeffs[i:i + 1].astype(np.float32))
            self.it.invoke()
            out[i] = self.it.get_tensor(self.oi)[0]
        return out


def similarity_reproj(solver, lm, var, coeffs):
    """Phase-1-style reprojection: cached coeffs, 2D similarity fit."""
    y = lm.astype(np.float64); N = len(y)
    w = 1.0 / (var.reshape(N, -1).astype(np.float64) + 1.0)
    w = w / w.mean(1, keepdims=True)
    T = solver.T[:, :2].copy(); T[:, 1] *= -1
    E = solver.E[:, :, :2].copy(); E[:, :, 1] *= -1
    V = T[None] + (coeffs[:, solver.free]
                    @ E.reshape(350, -1)).reshape(N, 729, 2)
    vx, vy, yx, yy = V[:, :, 0], V[:, :, 1], y[:, :, 0], y[:, :, 1]
    S = w.sum(1); Svx = (w * vx).sum(1); Svy = (w * vy).sum(1)
    Svv = (w * (vx * vx + vy * vy)).sum(1)
    M = np.zeros((N, 4, 4))
    M[:, 0, 0] = Svv; M[:, 1, 1] = Svv; M[:, 0, 2] = Svx; M[:, 0, 3] = Svy
    M[:, 1, 2] = -Svy; M[:, 1, 3] = Svx; M[:, 2, 0] = Svx
    M[:, 2, 1] = -Svy; M[:, 2, 2] = S; M[:, 3, 0] = Svy
    M[:, 3, 1] = Svx; M[:, 3, 3] = S
    rhs = np.stack([(w * (vx * yx + vy * yy)).sum(1),
                    (w * (vx * yy - vy * yx)).sum(1),
                    (w * yx).sum(1), (w * yy).sum(1)], axis=1)
    Tr = np.linalg.solve(M, rhs[:, :, None])[:, :, 0]
    a, b, tx, ty = Tr[:, 0], Tr[:, 1], Tr[:, 2], Tr[:, 3]
    proj = np.stack([a[:, None] * vx - b[:, None] * vy + tx[:, None],
                     b[:, None] * vx + a[:, None] * vy + ty[:, None]],
                    axis=2)
    return float(np.linalg.norm(proj - y, axis=2).mean())


def clip_feats(seq, peak_abs):
    peak = np.abs(seq).max(0) if peak_abs else seq.max(0)
    return np.concatenate([seq.mean(0), peak, seq.std(0)])


# ---------------------------------------------------------------- extract
def load_corpus(root, corpus):
    if corpus == 'cremad':
        meta = json.load(open(root / 'phase2' / 'meta.json'))
        rows = [dict(file=m['file'], stem=pathlib.Path(m['file']).stem,
                     actor=m['actor'], emotion=m['emotion'],
                     split=m['split']) for m in meta]
        dirs = dict(lm=root / 'phase2' / 'glr_sequence',
                    solved=root / 'phase2' / 'glr_solved',
                    mp=root / 'phase2' / 'mp')
    else:
        emo = {'01': 'NEUTRAL', '03': 'HAPPY', '04': 'SAD',
               '05': 'ANGRY', '06': 'FEAR', '07': 'DISGUST'}
        rows = []
        for f in sorted(os.listdir(root / 'glr_sequence_solved')):
            p = f[:-4].split('-')
            if p[2] not in emo:
                continue
            rows.append(dict(file=f[:-4] + '.mp4', stem=f[:-4],
                             actor=int(p[6]), emotion=emo[p[2]],
                             split='ravdess'))
        dirs = dict(lm=root / 'glr_sequence',
                    solved=root / 'glr_sequence_solved',
                    mp=root / 'mp_ravdess')
    return rows, dirs


def extract(root, out, corpus):
    rows, dirs = load_corpus(root, corpus)
    solver = SolverV2(root)
    mapper = Mapper(root / 'openxr_mapper' / 'model.tflite')
    actors = sorted({r['actor'] for r in rows})
    print(corpus, len(rows), 'clips', len(actors), 'actors', flush=True)
    # per-actor identity from neutral clips (internal only)
    betas = {}
    for a in actors:
        neu = [r for r in rows if r['actor'] == a
               and r['emotion'] == 'NEUTRAL']
        lm = np.concatenate([np.load(dirs['lm'] / (r['stem'] + '.npz'))['lm']
                             for r in neu])
        var = np.concatenate([np.load(dirs['lm'] / (r['stem'] + '.npz'))['var']
                              for r in neu])
        betas[a] = solver.fit_identity(lm, var)
        print(corpus, 'identity actor', a, 'neutral frames', len(lm),
              flush=True)
    arms = ['B0', 'B1', 'A', 'B1r', 'A2', 'B', 'B_openxr']
    feats = {a: [None] * len(rows) for a in arms}
    reproj = {'B1': [], 'B1r': [], 'B': []}
    coeff_rms = {a: [] for a in ['B1', 'B1r', 'B']}
    openxr_stats = {a: [] for a in ['A', 'A2', 'B_openxr']}
    t0 = time.time()
    for a in actors:
        idxs = [i for i, r in enumerate(rows) if r['actor'] == a]
        lms, vars_, bounds = [], [], [0]
        for i in idxs:
            d = np.load(dirs['lm'] / (rows[i]['stem'] + '.npz'))
            lms.append(d['lm']); vars_.append(d['var'])
            bounds.append(bounds[-1] + len(d['lm']))
        lm_all = np.concatenate(lms); var_all = np.concatenate(vars_)
        b1r_all, rp1 = solver.solve_frames(lm_all, var_all, beta=None)
        bb_all, rpb = solver.solve_frames(lm_all, var_all,
                                          beta=betas[a])
        for j, i in enumerate(idxs):
            r = rows[i]
            lo, hi = bounds[j], bounds[j + 1]
            z = np.load(dirs['mp'] / (r['stem'] + '.npz'),
                        allow_pickle=True)
            if int(z['frames']) == 0:
                feats['B0'][i] = np.full(156, np.nan)
            else:
                feats['B0'][i] = np.concatenate(
                    [z['mean'], z['peak'], z['std']]).astype(np.float64)
            b1 = np.load(dirs['solved'] / (r['stem'] + '.npz'))['cold'] \
                .astype(np.float64)
            b1r, bb = b1r_all[lo:hi], bb_all[lo:hi]
            reproj['B1'].append(similarity_reproj(
                solver, lm_all[lo:hi], var_all[lo:hi], b1))
            reproj['B1r'].append(float(rp1[lo:hi].mean()))
            reproj['B'].append(float(rpb[lo:hi].mean()))
            for name, seq in [('B1', b1), ('B1r', b1r), ('B', bb)]:
                feats[name][i] = clip_feats(seq, peak_abs=True)
                coeff_rms[name].append(float(np.sqrt((seq ** 2).mean())))
            for name, seq in [('A', b1), ('A2', b1r), ('B_openxr', bb)]:
                ox = mapper(seq)
                feats[name][i] = clip_feats(ox.astype(np.float64),
                                            peak_abs=False)
                openxr_stats[name].append([float(ox.mean()),
                                           float(ox.std()),
                                           float(ox.max())])
        print(corpus, 'actor', a, 'done', f'{time.time() - t0:.0f}s',
              flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f'feats_{corpus}.npz',
        **{a: np.array(feats[a]) for a in arms},
        actor=np.array([r['actor'] for r in rows]),
        emotion=np.array([r['emotion'] for r in rows]),
        split=np.array([r['split'] for r in rows]),
        clip_file=np.array([r['file'] for r in rows]))
    summary = dict(corpus=corpus, clips=len(rows), actors=len(actors),
                   reproj_px={k: float(np.mean(v))
                              for k, v in reproj.items()},
                   coeff_rms={k: float(np.mean(v))
                              for k, v in coeff_rms.items()},
                   openxr_mean_std_max={k: np.mean(v, 0).tolist()
                                        for k, v in openxr_stats.items()},
                   wall_s=time.time() - t0)
    json.dump(summary, open(out / f'extract_{corpus}.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    return summary


# ---------------------------------------------------------------- eval
def calibrate(X, y, actors, level):
    Xc = X.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == 'NEUTRAL'))[0]
        if len(neu) == 0:
            continue
        for i in np.where(actors == a)[0]:
            if y[i] == 'NEUTRAL' and len(neu) > 1:
                m = (np.nansum(X[neu, :level], 0)
                     - np.nan_to_num(X[i, :level])) / (len(neu) - 1)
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
        s = np.sqrt(0.5 * np.nanstd(Xc[neu], 0) ** 2
                    + 0.5 * glob ** 2) + 1e-9
        out[actors == a] = Xc[actors == a] / s * glob
    return out


def audio_norm(Xa, y, actors):
    out = Xa.copy(); glob = Xa.std(0)
    for a in sorted(set(actors)):
        neu = np.where((actors == a) & (y == 'NEUTRAL'))[0]
        for i in np.where(actors == a)[0]:
            others = neu[neu != i] if y[i] == 'NEUTRAL' else neu
            mu = Xa[others].mean(0)
            sd = np.sqrt(0.5 * Xa[others].std(0) ** 2
                         + 0.5 * glob ** 2) + 1e-9
            out[i] = (Xa[i] - mu) / sd * glob
    return out


def evaluate(root, out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    def load(corpus):
        z = np.load(out / f'feats_{corpus}.npz', allow_pickle=True)
        return {k: z[k] for k in z.files}
    cre, rav = load('cremad'), load('ravdess')
    # audio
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
    assert cre['audio33'].shape[1] == rav['audio33'].shape[1] == 33

    ARM_DIMS = {'B0': 52, 'B1': 383, 'A': 68, 'B1r': 383, 'A2': 68,
                'B': 383, 'B_openxr': 68}
    # ablation views on B (mean+peak blocks of selected dims)
    def ablate(X, dims):
        return np.concatenate([X[:, dims], X[:, 383 + np.array(dims)]],
                              axis=1)
    abl = {
        'B_eye': list(range(0, 200)),
        'B_lower': list(range(200, 350)),
        'B_top25': (list(range(0, 25)) + list(range(100, 125))
                    + list(range(200, 225))),
        'B_trunc250': (list(range(0, 50)) + list(range(100, 150))
                       + list(range(200, 350))),
    }
    for corpus_d in (cre, rav):
        for name, dims in abl.items():
            corpus_d[name] = ablate(corpus_d['B'], dims)
            ARM_DIMS[name] = len(dims)

    def meanpeak(X, dim):
        return X[:, :2 * dim]

    def prep(X, y, actors, dim, enrolled):
        X = meanpeak(X, dim)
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
        lambda_expr_idfit=LAMBDA_EXPR_IDFIT, id_dims=ID_DIMS)}
    rows_csv = []

    for enrolled in (False, True):
        cond = 'enrolled' if enrolled else 'population'
        # audio probs (rich in-corpus)
        Xa_tr = cre['audio_rich'][tr_mask]
        Xa_va = cre['audio_rich'][va_mask]
        if enrolled:
            Xa_tr = audio_norm(Xa_tr, ytr, act_tr)
            Xa_va = audio_norm(Xa_va, yva, act_va)
        aud_dev = np.zeros((len(ytr), 6)); aud_val = None
        for tri, tei in folds:
            aud_dev[tei] = logreg(Xa_tr[tri], ytr[tri], Xa_tr[tei])
        aud_val = logreg(Xa_tr, ytr, Xa_va)
        results[f'audio_{cond}'] = dict(
            dev=acc(aud_dev, ytr), valstar=acc(aud_val, yva))
        for arm, dim in ARM_DIMS.items():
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
                **{f'dev_{k}': v for k, v in neu_stats(dev[ok], ytr[ok]).items()},
                **{f'valstar_{k}': v for k, v in neu_stats(val, yva).items()})
            results[f'{arm}_{cond}'] = r
            rows_csv.append([arm, cond] + [round(100 * r[k], 2) for k in
                            ['face_dev', 'face_valstar', 'fused_dev',
                             'fused_valstar']])
            print(arm, cond, {k: round(v, 4) for k, v in r.items()},
                  flush=True)
        # secondary: dynamics (mean+peak+std) population only
        if not enrolled:
            for arm in ['B0', 'B1', 'A2', 'B', 'B_openxr']:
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

    # cross-corpus, population + enrolled, face + fused(33d audio)
    for enrolled in (False, True):
        cond = 'enrolled' if enrolled else 'population'
        for arm, dim in ARM_DIMS.items():
            Xc_tr = prep(cre[arm][tr_mask], ytr, act_tr, dim, enrolled)
            Xc_va = prep(cre[arm][va_mask], yva, act_va, dim, enrolled)
            Xr = prep(rav[arm], rav['emotion'], rav['actor'], dim,
                      enrolled)
            okc = ~np.isnan(Xc_tr[:, 0]); okr = ~np.isnan(Xr[:, 0])
            p_cr = hgb(Xc_tr[okc], ytr[okc], Xr)
            p_rc = hgb(Xr[okr], rav['emotion'][okr], Xc_va)
            # audio33
            Aa_tr, Aa_va, Aa_r = (cre['audio33'][tr_mask],
                                  cre['audio33'][va_mask], rav['audio33'])
            if enrolled:
                Aa_tr = audio_norm(Aa_tr, ytr, act_tr)
                Aa_va = audio_norm(Aa_va, yva, act_va)
                Aa_r = audio_norm(Aa_r, rav['emotion'], rav['actor'])
            pa_cr = logreg(Aa_tr, ytr, Aa_r)
            pa_rc = logreg(Aa_r, rav['emotion'], Aa_va)
            r = dict(
                cre_to_rav_face=acc(p_cr, rav['emotion']),
                cre_to_rav_fused=acc(fuse(p_cr, pa_cr), rav['emotion']),
                rav_to_cre_face=acc(p_rc, yva),
                rav_to_cre_fused=acc(fuse(p_rc, pa_rc), yva))
            results[f'xcorpus_{arm}_{cond}'] = r
            print('xcorpus', arm, cond,
                  {k: round(v, 4) for k, v in r.items()}, flush=True)
        results[f'xcorpus_audio33_{cond}'] = dict(
            cre_to_rav=acc(pa_cr, rav['emotion']),
            rav_to_cre=acc(pa_rc, yva))

    # identity probe on CREMA-D train pool, population features
    for arm in ['B0', 'B1', 'A', 'B1r', 'A2', 'B', 'B_openxr']:
        dim = ARM_DIMS[arm]
        X = meanpeak(cre[arm][tr_mask], dim)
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

    json.dump(results, open(out / 'metrics.json', 'w'), indent=1)
    with open(out / 'metrics.csv', 'w', newline='') as f:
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
    arms = ['B0', 'B1', 'A', 'B1r', 'A2', 'B', 'B_openxr']
    labels = ['B0', 'B1', 'A', 'B1r', 'A2', 'B', 'B>OX']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5),
                             gridspec_kw={'width_ratios': [2, 1]})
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
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel('accuracy %'); axes[0].set_ylim(0, 100)
    axes[0].set_title('Population (no enrollment), CREMA-D\n'
                      'dev = 5-fold actor CV, val* = consumed actors')
    axes[0].legend(fontsize=8); axes[0].grid(axis='y', alpha=0.3)
    probe = [100 * results[f'probe_{a}_all']['top1'] for a in arms]
    chance = 100 * results['probe_B0_all']['chance']
    axes[1].bar(x, probe, 0.55, color='darkred')
    axes[1].axhline(chance, color='k', ls='--',
                    label=f'chance {chance:.2f}%')
    for xi, v in zip(x, probe):
        axes[1].text(xi, v + 0.7, f'{v:.0f}', ha='center', fontsize=7)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel('actor-ID top-1 %')
    axes[1].set_title('Identity probe (lower = more disentangled)')
    axes[1].legend(fontsize=8); axes[1].grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'representation_audit.png', dpi=150)
    print('plot', out / 'representation_audit.png', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='.')
    ap.add_argument('--out', default='representation_audit_out')
    ap.add_argument('--stage', default='all',
                    choices=['extract', 'eval', 'all'])
    args = ap.parse_args()
    root = pathlib.Path(args.data_root)
    out = pathlib.Path(args.out)
    if args.stage in ('extract', 'all'):
        for corpus in ('cremad', 'ravdess'):
            extract(root, out, corpus)
    if args.stage in ('eval', 'all'):
        evaluate(root, out)


if __name__ == '__main__':
    main()
