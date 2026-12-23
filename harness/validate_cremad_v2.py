"""Frozen-config validation v2: CREMA-D actors 1011-1020 (untouched).
Configs pre-registered before seeing v2: baseline F0+A0 and the
domain-robust winner selected on RAVDESS dev LOAO only.
No parameter is tuned on v2; fusion weight frozen from dev."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, math, pathlib, sys
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
LABELS = ["ANGRY","DISGUST","FEAR","HAPPY","NEUTRAL","SAD"]
EMO = {"01":"NEUTRAL","02":"NEUTRAL","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}

def feats_A(seqs): return np.array([np.concatenate([S.mean(0),np.abs(S).max(0)]) for S in seqs])
def calibrate(X,y,actors,level=383):
    Xc = X.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            m = (X[neu,:level].sum(0)-X[i,:level])/(len(neu)-1) if y[i]=='NEUTRAL' else X[neu,:level].mean(0)
            Xc[i,:level] -= m
    return Xc
def face_transform(Xc, mode, y=None, actors=None):
    if mode == 'F0' or mode == 'F2': return Xc
    if mode in ('F1','F1b'):
        M,P = Xc[:,:383], Xc[:,383:]
        mn = np.linalg.norm(M,axis=1,keepdims=True)+1e-9
        pn = np.linalg.norm(P,axis=1,keepdims=True)+1e-9
        out = np.concatenate([M/mn,P/pn],axis=1)
        if mode=='F1b': out = np.concatenate([out,np.log(mn),np.log(pn)],axis=1)
        return out
    if mode == 'F3':
        out = Xc.copy(); glob = Xc.std(0)+1e-9
        for a in sorted(set(actors)):
            neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
            s = np.sqrt(0.5*Xc[neu].std(0)**2+0.5*glob**2)+1e-9
            out[actors==a] = Xc[actors==a]/s*glob
        return out
    raise ValueError(mode)

def audio_transform(Xa,y,actors,mode,glob=None):
    out = Xa.copy(); glob = Xa.std(0) if glob is None else glob
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            others = neu[neu!=i] if y[i]=='NEUTRAL' else neu
            mu = Xa[others].mean(0)
            if mode=='A0':
                out[i,0]-=mu[0]; out[i,3]-=mu[3]
            elif mode in ('A1','A3'):
                out[i]-=mu
            elif mode=='A2':
                sd = np.sqrt(0.5*Xa[others].std(0)**2+0.5*glob**2)+1e-9
                out[i] = (Xa[i]-mu)/sd*glob
    if mode=='A3':
        out = np.delete(out,[0,3,6,9,12]+list(range(15,27))+[31],axis=1)
    return out

# RAVDESS
clips_r = sorted(json.load(open(ROOT/'fixtures/audio_loao_probs.json')))
y_r = np.array([EMO[c.split('-')[2]] for c in clips_r])
act_r = np.array([int(c.split('-')[6].split('.')[0]) for c in clips_r])
X_r = np.load(ROOT/'glr_solver_results/faceA_features.npz')['X']
rows_r = json.load(open(ROOT/'fixtures/ravdess_audio.json'))
by = {r['file']:r for r in rows_r}; rows_r = [by[c] for c in clips_r]
Xa_r = np.array([r['x'] for r in rows_r],dtype=float)
# CREMA-D v2
meta = json.load(open(ROOT/'fixtures/cremad_v2_meta.json'))
y_c = np.array([c['emotion'] for c in meta]); act_c = np.array([c['actor'] for c in meta])
seqs_c = [np.load(ROOT/'cremad_v2_glr_solved'/(pathlib.Path(c['file']).stem+'.npz'))['cold'].astype(np.float64) for c in meta]
X_c = feats_A(seqs_c)
rows_c = json.load(open(ROOT/'fixtures/cremad_v2_audio.json'))
byc = {r['file']:r for r in rows_c}; rows_c = [byc[c['file']] for c in meta]
Xa_c = np.array([r['x'] for r in rows_c],dtype=float)
print('v2 clips',len(meta),'actors',sorted(set(act_c)),'frames/clip',round(float(np.mean([len(s) for s in seqs_c])),1),flush=True)

def run(face_mode, audio_mode, w_frozen, aug=None):
    keep = y_r!='SURPRISE'
    Xr = face_transform(calibrate(X_r,y_r,act_r),face_mode,y_r,act_r)[keep]; yr = y_r[keep]
    Xc_ = face_transform(calibrate(X_c,y_c,act_c),face_mode,y_c,act_c)
    sel = np.argsort(-Xr.var(0))[:200]
    Xtr,ytr = Xr[:,sel],yr
    if aug:
        Xtr = np.concatenate([Xtr]+[Xtr*s for s in aug]); ytr = np.concatenate([ytr]*(1+len(aug)))
    clf = HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=15)
    clf.fit(Xtr,ytr); fp = clf.predict_proba(Xc_[:,sel]); fcls = list(clf.classes_)
    Xar = audio_transform(Xa_r,y_r,act_r,audio_mode)[keep]
    Xac = audio_transform(Xa_c,y_c,act_c,audio_mode,glob=Xa_r.std(0))
    aclf = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1.0))
    aclf.fit(Xar,yr); ap = aclf.predict_proba(Xac); acls = list(aclf.classes_)
    def rep(name,pred):
        per = {l:f"{int((pred[y_c==l]==l).sum())}/{int((y_c==l).sum())}" for l in LABELS}
        acc = float(np.mean(pred==y_c)); print(name,round(acc,4),per,flush=True)
        return {'acc':acc,'per_class':per}
    res = {}
    res['face'] = rep(f'{face_mode} face',np.array([fcls[i] for i in fp.argmax(1)]))
    res['audio'] = rep(f'{audio_mode} audio',np.array([acls[i] for i in ap.argmax(1)]))
    for w in sorted(set([0.4,0.5,0.6,w_frozen])):
        pred = []
        for i in range(len(y_c)):
            s = {l:w*math.log(max(fp[i][fcls.index(l)],1e-6))+(1-w)*math.log(max(ap[i][acls.index(l)],1e-6)) for l in LABELS}
            pred.append(max(s,key=s.get))
        res[f'fused_w{w}'] = rep(f'fused w{w}'+(' (FROZEN)' if w==w_frozen else ' (diagnostic)'),np.array(pred))
    # prediction collapse diagnostic
    for name,pred in [('face',np.array([fcls[i] for i in fp.argmax(1)])),
                      ('audio',np.array([acls[i] for i in ap.argmax(1)]))]:
        dist = {l:int((pred==l).sum()) for l in LABELS}
        print(face_mode,audio_mode,name,'pred dist',dist,flush=True)
        res[name+'_pred_dist'] = dist
    return res

if __name__ == '__main__':
    # args: robust_face robust_audio w_frozen [aug scales csv]
    rf, ra, w = sys.argv[1], sys.argv[2], float(sys.argv[3])
    aug = [float(s) for s in sys.argv[4].split(',')] if len(sys.argv)>4 and sys.argv[4]!='-' else None
    out = {}
    print('== baseline F0+A0 w0.5 (pre-registered reference)')
    out['baseline_F0_A0'] = run('F0','A0',0.5)
    print(f'== robust {rf}+{ra} w{w} aug={aug} (dev-selected, frozen)')
    out[f'robust_{rf}_{ra}'] = run(rf,ra,w,aug)
    json.dump(out,open(ROOT/'cremad_v2_results.json','w'),indent=1)
    print('saved')
