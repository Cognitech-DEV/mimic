"""Frozen-config CREMA-D validation: GNM full-window A + audio fusion.
Train on RAVDESS only (6-class subset, excl SURPRISE), no CREMA-D tuning.
Fusion weight frozen w0.5; weight curve diagnostic only."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, math, pathlib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=pathlib.Path('/home/hatch/workspace/mimic-harness')
LABELS=["ANGRY","DISGUST","FEAR","HAPPY","NEUTRAL","SAD"]
EMO={"01":"NEUTRAL","02":"NEUTRAL","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}

def feats_A(seqs): return np.array([np.concatenate([S.mean(0),np.abs(S).max(0)]) for S in seqs])
def calibrate(X,y,actors,level=383):
    Xc=X.copy()
    for a in sorted(set(actors)):
        neu=np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            m=(X[neu,:level].sum(0)-X[i,:level])/(len(neu)-1) if y[i]=='NEUTRAL' else X[neu,:level].mean(0)
            Xc[i,:level]-=m
    return Xc

# RAVDESS face
audio_r=json.load(open(ROOT/'fixtures/audio_loao_probs.json')); clips_r=sorted(audio_r)
y_r=np.array([EMO[c.split('-')[2]] for c in clips_r]); act_r=np.array([int(c.split('-')[6].split('.')[0]) for c in clips_r])
seqs_r=[np.load(ROOT/'glr_sequence_solved'/(pathlib.Path(c).stem+'.npz'))['cold'].astype(np.float64) for c in clips_r]
X_r=feats_A(seqs_r)
# CREMA-D face
meta=json.load(open(ROOT/'fixtures/cremad_blendshapes.json'))['clips']
y_c=np.array([c['emotion'] for c in meta]); act_c=np.array([int(c['actor']) for c in meta])
seqs_c=[np.load(ROOT/'cremad_glr_solved'/(pathlib.Path(c['file']).stem+'.npz'))['cold'].astype(np.float64) for c in meta]
X_c=feats_A(seqs_c)
print('frames/clip RAV',np.mean([len(s) for s in seqs_r]),'CREMA',np.mean([len(s) for s in seqs_c]),flush=True)

keep=y_r!='SURPRISE'
Xr_c=calibrate(X_r,y_r,act_r)[keep]; yr=y_r[keep]
Xc_c=calibrate(X_c,y_c,act_c)
sel=np.argsort(-Xr_c.var(0))[:200]
clf=HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=15)
clf.fit(Xr_c[:,sel],yr)
face_p=clf.predict_proba(Xc_c[:,sel]); face_cls=list(clf.classes_)

# audio: train logreg on RAVDESS fixture (6-class), baseline norm dims 0,3
def audio_X(rows):
    base={}
    for a in sorted({r['actor'] for r in rows}):
        selx=[r['x'] for r in rows if r['actor']==a and r['emotion'] in ('NEUTRAL','CALM')]
        base[a]=np.mean(selx,axis=0)
    out=[]
    for r in rows:
        x=np.array(r['x'],dtype=float); x[0]-=base[r['actor']][0]; x[3]-=base[r['actor']][3]; out.append(x)
    return np.array(out)
rows_r=json.load(open(ROOT/'fixtures/ravdess_audio.json'))
rows_c=json.load(open(ROOT/'fixtures/cremad_audio.json'))
# align cremad audio rows to meta order
by={r['file']:r for r in rows_c}; rows_c=[by[c['file']] for c in meta]
Xa_r=audio_X(rows_r); ya_r=np.array(['NEUTRAL' if r['emotion']=='CALM' else r['emotion'] for r in rows_r])
Xa_c=audio_X(rows_c)
keepa=ya_r!='SURPRISE'
aclf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1.0))
aclf.fit(Xa_r[keepa],ya_r[keepa])
audio_p=aclf.predict_proba(Xa_c); audio_cls=list(aclf.classes_)

def report(name,pred):
    acc=float(np.mean(pred==y_c)); per={}
    for l in LABELS:
        m=y_c==l; per[l]=f"{int((pred[m]==l).sum())}/{int(m.sum())}"
    print(name,round(acc,4),per,flush=True); return acc,per
face_pred=np.array([face_cls[i] for i in face_p.argmax(1)])
audio_pred=np.array([audio_cls[i] for i in audio_p.argmax(1)])
res={}
res['face']=report('CREMA face',face_pred)
res['audio']=report('CREMA audio',audio_pred)
for wf in [0.3,0.4,0.5,0.6,0.7]:
    pred=[]
    for i in range(len(y_c)):
        s={l:wf*math.log(max(face_p[i][face_cls.index(l)],1e-6))+(1-wf)*math.log(max(audio_p[i][audio_cls.index(l)],1e-6)) for l in LABELS}
        pred.append(max(s,key=s.get))
    res[f'fusion_w{wf}']=report(f'CREMA fusion w{wf}'+(' (FROZEN)' if wf==0.5 else ' (diagnostic)'),np.array(pred))
json.dump({k:{'acc':v[0],'per_class':v[1]} for k,v in res.items()},open(ROOT/'cremad_fusion_results.json','w'),indent=1)
print('saved')
