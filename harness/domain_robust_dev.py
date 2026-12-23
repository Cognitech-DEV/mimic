"""Academic group: domain-robust features, RAVDESS dev LOAO only.
Face amplitude-invariance variants x audio normalization variants.
Selection on dev only; frozen winner goes to CREMA-D validation v2."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, math, pathlib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
LABELS = ["ANGRY","DISGUST","FEAR","HAPPY","NEUTRAL","SAD","SURPRISE"]
EMO = {"01":"NEUTRAL","02":"NEUTRAL","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}
audio_probs = json.load(open(ROOT/'fixtures/audio_loao_probs.json')); clips = sorted(audio_probs)
y = np.array([EMO[c.split('-')[2]] for c in clips])
actors = np.array([int(c.split('-')[6].split('.')[0]) for c in clips])
intensity = np.array([c.split('-')[3] for c in clips])  # 01 normal 02 strong

cache = ROOT/'glr_solver_results/faceA_features.npz'
if cache.exists():
    X = np.load(cache)['X']
else:
    seqs = [np.load(ROOT/'glr_sequence_solved'/(pathlib.Path(c).stem+'.npz'))['cold'].astype(np.float64) for c in clips]
    X = np.array([np.concatenate([S.mean(0), np.abs(S).max(0)]) for S in seqs])
    np.savez(cache, X=X)
print('face X', X.shape, flush=True)

def calibrate(X, y, actors, level=383):
    Xc = X.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            m = (X[neu,:level].sum(0)-X[i,:level])/(len(neu)-1) if y[i]=='NEUTRAL' else X[neu,:level].mean(0)
            Xc[i,:level] -= m
    return Xc

Xc = calibrate(X, y, actors)

def direction(Xc, keep_norm=False):
    M, P = Xc[:,:383], Xc[:,383:]
    mn = np.linalg.norm(M,axis=1,keepdims=True)+1e-9
    pn = np.linalg.norm(P,axis=1,keepdims=True)+1e-9
    out = np.concatenate([M/mn, P/pn],axis=1)
    if keep_norm:
        out = np.concatenate([out, np.log(mn), np.log(pn)],axis=1)
    return out

def actor_scale(Xc):
    # divide by per-actor neutral-clip feature scale (pooled shrinkage)
    out = Xc.copy(); glob = Xc.std(0)+1e-9
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        s = Xc[neu].std(0)
        s = np.sqrt(0.5*s**2 + 0.5*glob**2) + 1e-9
        out[actors==a] = Xc[actors==a]/s*glob
    return out

FACE = {
 'F0_baseline': (Xc, None),
 'F1_direction': (direction(Xc), None),
 'F1b_direction+norm': (direction(Xc, True), None),
 'F3_actor_scale': (actor_scale(Xc), None),
 'F2_intensity_aug': (Xc, [0.4,0.7,1.4]),
 'F1+F2_dir_aug': (direction(Xc), [0.4,0.7,1.4]),  # aug on direction ~ no-op scale; sanity
}

def loao_face(Xf, aug=None, k=200):
    probs = np.zeros((len(y), len(LABELS)))
    for held in sorted(set(actors)):
        tr, te = actors!=held, actors==held
        sel = np.argsort(-Xf[tr].var(0))[:k]
        Xtr, ytr = Xf[tr][:,sel], y[tr]
        if aug:
            Xtr = np.concatenate([Xtr]+[Xtr*s for s in aug]); ytr = np.concatenate([ytr]*(1+len(aug)))
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15)
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xf[te][:,sel])
        for j,c in enumerate(clf.classes_): probs[te, LABELS.index(c)] = p[:,j]
    return probs

# ---- audio variants ----
rows = json.load(open(ROOT/'fixtures/ravdess_audio.json'))
by = {r['file']: r for r in rows}; rows = [by[c] for c in clips]
Xa = np.array([r['x'] for r in rows], dtype=float)
assert all(('NEUTRAL' if r['emotion']=='CALM' else r['emotion'])==yy for r,yy in zip(rows,y))

def audio_norm(mode):
    out = Xa.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            others = neu[neu!=i] if y[i]=='NEUTRAL' else neu
            mu = Xa[others].mean(0)
            if mode=='A0':
                out[i,0] -= mu[0]; out[i,3] -= mu[3]
            elif mode in ('A1','A3'):
                out[i] -= mu
            elif mode=='A2':
                sd = Xa[others].std(0); glob = Xa.std(0)
                sd = np.sqrt(0.5*sd**2+0.5*glob**2)+1e-9
                out[i] = (Xa[i]-mu)/sd*glob
    if mode=='A3':  # shape-only: drop absolute-level dims
        drop = [0,3,6,9,12]+list(range(15,27))+[31]
        out = np.delete(out, drop, axis=1)
    return out

def loao_audio(Xf):
    probs = np.zeros((len(y), len(LABELS)))
    for held in sorted(set(actors)):
        tr, te = actors!=held, actors==held
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(Xf[tr], y[tr]); p = clf.predict_proba(Xf[te])
        for j,c in enumerate(clf.classes_): probs[te, LABELS.index(c)] = p[:,j]
    return probs

def acc(probs): return float(np.mean(np.array(LABELS)[probs.argmax(1)]==y))
def fuse(fp, ap, w):
    s = w*np.log(np.maximum(fp,1e-6)) + (1-w)*np.log(np.maximum(ap,1e-6))
    return float(np.mean(np.array(LABELS)[s.argmax(1)]==y))

results = {}
face_probs = {}
for name,(Xf,aug) in FACE.items():
    p = loao_face(Xf, aug); face_probs[name] = p
    results[name] = {'face': acc(p)}
    print(name, 'face', round(acc(p),4), flush=True)
audio_p = {}
for mode in ['A0','A1','A2','A3']:
    p = loao_audio(audio_norm(mode)); audio_p[mode] = p
    results[mode] = {'audio': acc(p)}
    print(mode, 'audio', round(acc(p),4), flush=True)
# reference existing audio probs
ref = np.zeros((len(y),len(LABELS)))
for i,c in enumerate(clips):
    cls,p = audio_probs[c]
    for j,cc in enumerate(cls): ref[i,LABELS.index(cc)] = p[j]
print('audio ref (existing fixture)', round(acc(ref),4), flush=True)
results['audio_ref'] = {'audio': acc(ref)}

for fname,fp in face_probs.items():
    for aname,ap in list(audio_p.items())+[('ref',ref)]:
        for w in [0.4,0.5,0.6]:
            results[f'{fname}+{aname}'] = results.get(f'{fname}+{aname}',{})
            results[f'{fname}+{aname}'][f'fused_w{w}'] = fuse(fp,ap,w)
    best = max(((fuse(fp,ap,w),aname,w) for aname,ap in list(audio_p.items())+[('ref',ref)] for w in [0.4,0.5,0.6]))
    print(fname,'best fused',round(best[0],4),best[1],'w',best[2],flush=True)

# per-intensity for baseline vs direction (face)
for name in ['F0_baseline','F1_direction','F2_intensity_aug']:
    pred = np.array(LABELS)[face_probs[name].argmax(1)]
    for inten in ['01','02']:
        m = intensity==inten
        print(name,'intensity',inten,round(float(np.mean(pred[m]==y[m])),4),int(m.sum()),flush=True)

np.savez(ROOT/'glr_solver_results/domain_robust_dev_probs.npz',
         **{f'face_{k}':v for k,v in face_probs.items()},
         **{f'audio_{k}':v for k,v in audio_p.items()}, audio_ref=ref, y=y, actors=actors)
json.dump(results, open(ROOT/'domain_robust_dev_results.json','w'), indent=1)
print('saved')
