"""Pair4 academic: multi-corpus training + L2 semantic features.
Train pool: RAVDESS 480 + CREMA-D consumed actors 1001-1015.
Validation: CREMA-D 1016-1020 untouched, zero tuning, fusion w0.5 frozen.
Dev: RAVDESS LOAO (held actor out; CREMA train always in).
Configs pre-registered: GNM F3, blendshape, blendshape+L2, GNM+L2;
audio A2 multi-corpus. All reported on validation (multiple-comparison
note in report)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, math, pathlib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT = pathlib.Path('.')
LABELS = ["ANGRY","DISGUST","FEAR","HAPPY","NEUTRAL","SAD","SURPRISE"]
EMO = {"01":"NEUTRAL","02":"NEUTRAL","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}

# ---------- load pools ----------
def ravdess_meta():
    clips = sorted(p.name for p in (ROOT/'data/clips').glob('*.mp4'))
    return [{'file':c,'actor':int(c.split('-')[6].split('.')[0]),'emotion':EMO[c.split('-')[2]],'corpus':'R'} for c in clips]
def cremad_meta(actors):
    EMOC = {'ANG':'ANGRY','DIS':'DISGUST','FEA':'FEAR','HAP':'HAPPY','NEU':'NEUTRAL','SAD':'SAD'}
    clips = sorted(p.name for p in (ROOT/'crema-d/VideoFlash').glob('*.flv') if int(p.name.split('_')[0]) in actors)
    return [{'file':c,'actor':int(c.split('_')[0]),'emotion':EMOC[c.split('_')[2]],'corpus':'C'} for c in clips]

R = ravdess_meta(); Ctr = cremad_meta(range(1001,1016)); Cval = cremad_meta(range(1016,1021))
print('pools', len(R), len(Ctr), len(Cval), flush=True)

def gnm_feats(meta):
    X = []
    for m in meta:
        stem = pathlib.Path(m['file']).stem
        for d in ['glr_sequence_solved','cremad_glr_solved','cremad_v2_glr_solved','cremad_val_glr_solved']:
            p = ROOT/d/(stem+'.npz')
            if p.exists():
                S = np.load(p)['cold'].astype(np.float64); break
        else:
            raise FileNotFoundError(stem)
        X.append(np.concatenate([S.mean(0), np.abs(S).max(0)]))
    return np.array(X)

BS_NAMES = None
def bs_feats(meta):
    global BS_NAMES
    X = []
    # json caches for R and C 1001-1010
    cache = {}
    for f in ['fixtures/ravdess_blendshapes.json','fixtures/cremad_blendshapes.json']:
        d = json.load(open(ROOT/f))
        for c in d['clips']: cache[c['file']] = c
    for m in meta:
        stem = pathlib.Path(m['file']).stem
        mp = None
        for d in ['mp_ravdess','mp_cremad']:
            p = ROOT/d/(stem+'.npz')
            if p.exists(): mp = np.load(p, allow_pickle=True); break
        if mp is not None:
            BS_NAMES = list(mp['names'])
            X.append(np.concatenate([mp['mean'], mp['peak']]))
        else:
            c = cache[m['file']]
            names = list(c['mean'].keys()); BS_NAMES = names
            X.append(np.array([c['mean'][n] for n in names] + [c['peak'][n] for n in names]))
    return np.array(X, dtype=np.float64)

AU_MAP = {  # FACS AU approx from blendshapes (L/R averaged in code)
 'AU1':['browInnerUp'],'AU2':['browOuterUpLeft','browOuterUpRight'],
 'AU4':['browDownLeft','browDownRight'],'AU5':['eyeWideLeft','eyeWideRight'],
 'AU6':['cheekSquintLeft','cheekSquintRight'],'AU7':['eyeSquintLeft','eyeSquintRight'],
 'AU9':['noseSneerLeft','noseSneerRight'],'AU10':['mouthUpperUpLeft','mouthUpperUpRight'],
 'AU12':['mouthSmileLeft','mouthSmileRight'],'AU14':['mouthDimpleLeft','mouthDimpleRight'],
 'AU15':['mouthFrownLeft','mouthFrownRight'],'AU17':['mouthLowerDownLeft','mouthLowerDownRight'],
 'AU20':['mouthStretchLeft','mouthStretchRight'],'AU23':['mouthPressLeft','mouthPressRight'],
 'AU24':['mouthClose'],'AU25':['jawOpen'],'AU26':['mouthOpen'] if False else ['jawForward'],
 'AU43':['eyeBlinkLeft','eyeBlinkRight']}
def l2_feats(meta, Xbs):
    n = len(BS_NAMES); idx = {name:i for i,name in enumerate(BS_NAMES)}
    mean, peak = Xbs[:,:n], Xbs[:,n:]
    cols = []
    for au, names in AU_MAP.items():
        ids = [idx[x] for x in names if x in idx]
        cols.append(mean[:,ids].mean(1)); cols.append(peak[:,ids].mean(1))
        if len(ids)==2:
            cols.append(np.abs(mean[:,ids[0]]-mean[:,ids[1]]))
            cols.append(np.abs(peak[:,ids[0]]-peak[:,ids[1]]))
    # pose/gaze where mp cache exists (R + C1011-1020); C1001-1010 missing -> actor-mean impute later flag
    pose = np.full((len(meta), 18), np.nan); gaze = np.full((len(meta), 12), np.nan)
    for i,m in enumerate(meta):
        stem = pathlib.Path(m['file']).stem
        for d in ['mp_ravdess','mp_cremad']:
            p = ROOT/d/(stem+'.npz')
            if p.exists():
                z = np.load(p, allow_pickle=True)
                if 'pose_mean' in z:
                    pose[i] = np.concatenate([z['pose_mean'], z['pose_std'], z['pose_range']])
                if 'gaze_mean' in z:
                    gaze[i] = np.concatenate([z['gaze_mean'], z['gaze_std']])
                break
    return np.column_stack(cols + [pose, gaze])

def audio_feats(meta):
    cache = {}
    for f in ['fixtures/ravdess_audio.json','fixtures/cremad_audio.json','fixtures/cremad_v2_audio.json','fixtures/cremad_val_audio.json']:
        for r in json.load(open(ROOT/f)): cache[r['file']] = r['x']
    return np.array([cache[m['file']] for m in meta], dtype=np.float64)

def calibrate(X, y, actors, level):
    Xc = X.copy()
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        if len(neu)==0: continue
        for i in np.where(actors==a)[0]:
            if y[i]=='NEUTRAL' and len(neu)>1:
                m = (np.nansum(X[neu,:level],0)-np.nan_to_num(X[i,:level]))/(len(neu)-1)
            else:
                m = np.nanmean(X[neu,:level],0)
            Xc[i,:level] = X[i,:level]-m
    return Xc

def actor_scale(Xc, y, actors, glob=None):
    out = Xc.copy(); glob = np.nanstd(Xc,0)+1e-9 if glob is None else glob
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        if len(neu)==0: continue
        s = np.sqrt(0.5*np.nanstd(Xc[neu],0)**2+0.5*glob**2)+1e-9
        out[actors==a] = Xc[actors==a]/s*glob
    return out, glob

def audio_A2(Xa, y, actors, glob=None):
    out = Xa.copy(); glob = Xa.std(0) if glob is None else glob
    for a in sorted(set(actors)):
        neu = np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            others = neu[neu!=i] if y[i]=='NEUTRAL' else neu
            mu = Xa[others].mean(0)
            sd = np.sqrt(0.5*Xa[others].std(0)**2+0.5*glob**2)+1e-9
            out[i] = (Xa[i]-mu)/sd*glob
    return out

def gb_probs(Xtr,ytr,Xte,k=200):
    sel = np.argsort(-np.nanvar(Xtr,0))[:min(k,Xtr.shape[1])]
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15)
    clf.fit(np.nan_to_num(Xtr[:,sel]), ytr)
    p = clf.predict_proba(np.nan_to_num(Xte[:,sel]))
    out = np.zeros((len(Xte), len(LABELS)))
    for j,c in enumerate(clf.classes_): out[:,LABELS.index(c)] = p[:,j]
    return out

def logreg_probs(Xtr,ytr,Xte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    clf.fit(Xtr,ytr); p = clf.predict_proba(Xte)
    out = np.zeros((len(Xte), len(LABELS)))
    for j,c in enumerate(clf.classes_): out[:,LABELS.index(c)] = p[:,j]
    return out

def acc(probs, y): return float((np.array(LABELS)[probs.argmax(1)]==y).mean())
def fuse(pf, pa, w=0.5):
    return w*np.log(np.maximum(pf,1e-6))+(1-w)*np.log(np.maximum(pa,1e-6))

# build feature pools
pools = {}
for name, meta in [('R',R),('Ctr',Ctr),('Cval',Cval)]:
    y = np.array([m['emotion'] for m in meta]); act = np.array([m['actor'] for m in meta])
    gnm = gnm_feats(meta); bs = bs_feats(meta); l2 = l2_feats(meta, bs); aud = audio_feats(meta)
    pools[name] = dict(meta=meta,y=y,act=act,gnm=gnm,bs=bs,l2=l2,aud=aud)
    print(name, gnm.shape, bs.shape, l2.shape, aud.shape, 'l2 nan frac', round(float(np.isnan(l2).mean()),3), flush=True)

CONFIGS = {
 'gnm_F3':        lambda P: actor_scale(calibrate(P['gnm'],P['y'],P['act'],383),P['y'],P['act'])[0],
 'blendshape':    lambda P: calibrate(P['bs'],P['y'],P['act'],52),
 'blendshape+L2': lambda P: np.hstack([calibrate(P['bs'],P['y'],P['act'],52),
                                       calibrate(P['l2'],P['y'],P['act'],P['l2'].shape[1])]),
 'gnm+L2':        lambda P: np.hstack([actor_scale(calibrate(P['gnm'],P['y'],P['act'],383),P['y'],P['act'])[0],
                                       calibrate(P['l2'],P['y'],P['act'],P['l2'].shape[1])]),
 'L2_only':       lambda P: calibrate(P['l2'],P['y'],P['act'],P['l2'].shape[1]),
}
# note: actor_scale glob computed per pool (unsupervised, no label leak; same as pair3 protocol)

results = {}
# ---- audio multi-corpus ----
def audio_probs_dev_val():
    dev = np.zeros((len(R),len(LABELS)))
    Xa_R = audio_A2(pools['R']['aud'],pools['R']['y'],pools['R']['act'])
    Xa_C = audio_A2(pools['Ctr']['aud'],pools['Ctr']['y'],pools['Ctr']['act'])
    Xa_V = audio_A2(pools['Cval']['aud'],pools['Cval']['y'],pools['Cval']['act'])
    for held in sorted(set(pools['R']['act'])):
        tr = pools['R']['act']!=held; te = ~tr
        dev[te] = logreg_probs(np.vstack([Xa_R[tr],Xa_C]),
                               np.concatenate([pools['R']['y'][tr],pools['Ctr']['y']]), Xa_R[te])
    val = logreg_probs(np.vstack([Xa_R,Xa_C]),
                       np.concatenate([pools['R']['y'],pools['Ctr']['y']]), Xa_V)
    return dev, val
aud_dev, aud_val = audio_probs_dev_val()
print('audio dev', round(acc(aud_dev,pools['R']['y']),4), 'val', round(acc(aud_val,pools['Cval']['y']),4), flush=True)

for cname, fn in CONFIGS.items():
    XR, XC, XV = fn(pools['R']), fn(pools['Ctr']), fn(pools['Cval'])
    dev = np.zeros((len(R),len(LABELS)))
    for held in sorted(set(pools['R']['act'])):
        tr = pools['R']['act']!=held; te = ~tr
        dev[te] = gb_probs(np.vstack([XR[tr],XC]),
                           np.concatenate([pools['R']['y'][tr],pools['Ctr']['y']]), XR[te])
    val = gb_probs(np.vstack([XR,XC]),
                   np.concatenate([pools['R']['y'],pools['Ctr']['y']]), XV)
    r = dict(face_dev=acc(dev,pools['R']['y']), face_val=acc(val,pools['Cval']['y']),
             fused_dev=acc(fuse(dev,aud_dev),pools['R']['y']),
             fused_val=acc(fuse(val,aud_val),pools['Cval']['y']))
    r['gap_fused'] = r['fused_val']-r['fused_dev']
    # per-class val fused
    pred = np.array(LABELS)[fuse(val,aud_val).argmax(1)]
    r['per_class_val'] = {l:[int(((pred==l)&(pools['Cval']['y']==l)).sum()),
                             int((pools['Cval']['y']==l).sum())] for l in LABELS if (pools['Cval']['y']==l).sum()}
    results[cname] = r
    print(cname, {k:round(v,4) for k,v in r.items() if isinstance(v,float)}, flush=True)

results['_audio'] = dict(dev=acc(aud_dev,pools['R']['y']), val=acc(aud_val,pools['Cval']['y']))
json.dump(results, open(ROOT/'pair4_results.json','w'), indent=1)
print('DONE')
