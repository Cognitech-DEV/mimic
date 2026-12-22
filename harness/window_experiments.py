"""Sliding-window + fusion scheme experiments (LOAO).

Windows are trailing windows ending at clip end (simulating streaming
decision at time t with W seconds of history). Face window features:
baseline-calibrated mean + peak of blendshapes in window. Audio window
features: mean/std/range of frame features in window, F0/energy
baseline-normalized per actor.
Schemes: face-only, audio-only, late log-linear (0.7/0.3), early concat.
Cost model: decision latency = max window; updates/s at stride 0.25s;
per-update classifier cost negligible; feature extraction cost measured
in extract_timeseries.py (face ms/frame, audio s/clip) -> per-second cost.
"""
import collections, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

z = np.load('/home/hatch/workspace/mimic-harness/fixtures/timeseries.npz', allow_pickle=True)
data = z['data'][0]; names = list(z['names'])
FEAT = ["mouthSmileLeft","mouthSmileRight","mouthFrownLeft","mouthFrownRight","browDownLeft","browDownRight","browInnerUp","browOuterUpLeft","browOuterUpRight","eyeWideLeft","eyeWideRight","noseSneerLeft","noseSneerRight","jawOpen","mouthPressLeft","mouthPressRight","cheekSquintLeft","cheekSquintRight","mouthStretchLeft","mouthStretchRight","eyeSquintLeft","eyeSquintRight","mouthUpperUpLeft","mouthUpperUpRight","mouthLowerDownLeft","mouthLowerDownRight","mouthDimpleLeft","mouthDimpleRight"]
IDX = [names.index(f) for f in FEAT]
def exp(r): return 'NEUTRAL' if r['emotion']=='CALM' else r['emotion']
# per-actor baselines from full-clip neutral+calm means
base_f, base_a = {}, {}
for a in sorted({r['actor'] for r in data.values()}):
    sel=[r for r in data.values() if r['actor']==a and r['emotion'] in ('NEUTRAL','CALM')]
    base_f[a]=np.mean([r['face'][:,IDX].mean(axis=0) for r in sel],axis=0)
    base_a[a]=np.mean([r['audio'].mean(axis=0) for r in sel],axis=0)

def face_feat(r, W):
    n = max(1,int(W*r['fps'])); seg = r['face'][-n:,IDX]
    cal = np.clip(seg - base_f[r['actor']], 0, None)
    return np.concatenate([cal.mean(axis=0), cal.max(axis=0)])
def audio_feat(r, W):
    n = max(2,int(W/r['audio_hop_s'])); seg = r['audio'][-n:].copy()
    seg[:,0]-=base_a[r['actor']][0]; seg[:,1]-=base_a[r['actor']][1]
    return np.concatenate([seg.mean(axis=0), seg.std(axis=0),
                           np.percentile(seg,90,axis=0)-np.percentile(seg,10,axis=0)])

WINDOWS=[0.5,1.0,1.5,2.0,3.0,4.0]
rows=list(data.values())
def loao_probs(feat_fn, W):
    probs={}
    for held in sorted({r['actor'] for r in rows}):
        tr=[r for r in rows if r['actor']!=held]; te=[r for r in rows if r['actor']==held]
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1.0))
        clf.fit([feat_fn(r,W) for r in tr],[exp(r) for r in tr])
        for r,p in zip(te,clf.predict_proba([feat_fn(r,W) for r in te])):
            probs[id(r)]=(list(clf.classes_),p)
    return probs
def acc_from_probs(probs):
    cor=0; per=collections.defaultdict(lambda:[0,0])
    for r in rows:
        cls,p=probs[id(r)]; pred=cls[int(np.argmax(p))]
        per[exp(r)][1]+=1; per[exp(r)][0]+= pred==exp(r); cor+= pred==exp(r)
    return cor/len(rows), per

face_probs={W:loao_probs(face_feat,W) for W in WINDOWS}
audio_probs={W:loao_probs(audio_feat,W) for W in WINDOWS}
labels=sorted({exp(r) for r in rows})
def fuse(fp,ap,wf=0.7):
    out={}
    for r in rows:
        fc,f=fp[id(r)]; ac,a=ap[id(r)]; s={}
        for lab in labels:
            s[lab]=wf*math.log(max(f[fc.index(lab)],1e-6))+(1-wf)*math.log(max(a[ac.index(lab)],1e-6))
        out[id(r)]=(labels,np.array([math.exp(s[l]) for l in labels]))
    return out

results={}
for W in WINDOWS:
    results[('face',W)]=acc_from_probs(face_probs[W])[0]
    results[('audio',W)]=acc_from_probs(audio_probs[W])[0]
    results[('late_sameW',W)]=acc_from_probs(fuse(face_probs[W],audio_probs[W]))[0]
# heatmap face W x audio W late fusion
heat=np.zeros((len(WINDOWS),len(WINDOWS)))
for i,wf_ in enumerate(WINDOWS):
    for j,wa_ in enumerate(WINDOWS):
        heat[i,j]=acc_from_probs(fuse(face_probs[wf_],audio_probs[wa_]))[0]
# early concat at matched windows
for W in WINDOWS:
    probs=loao_probs(lambda r,w: np.concatenate([face_feat(r,w),audio_feat(r,w)]),W)
    results[('early',W)]=acc_from_probs(probs)[0]
# best config per-class
bi,bj=np.unravel_index(np.argmax(heat),heat.shape)
best=acc_from_probs(fuse(face_probs[WINDOWS[bi]],audio_probs[WINDOWS[bj]]))
print(json.dumps({f"{k[0]}_{k[1]}":round(v,4) for k,v in results.items()},indent=1))
print('heatmap rows=faceW cols=audioW', WINDOWS); print(np.round(heat,3))
print('best late fusion faceW',WINDOWS[bi],'audioW',WINDOWS[bj],'acc',round(best[0],4))
for k in sorted(best[1]): print(k,best[1][k])

fig,axes=plt.subplots(1,3,figsize=(16,4.5))
for key,style in [('face','o-'),('audio','s-'),('late_sameW','^-'),('early','d-')]:
    axes[0].plot(WINDOWS,[results[(key,W)]*100 for W in WINDOWS],style,label=key)
axes[0].set_xlabel('window (s)'); axes[0].set_ylabel('LOAO accuracy (%)')
axes[0].set_title('Accuracy vs window size'); axes[0].legend(); axes[0].grid(alpha=.3)
im=axes[1].imshow(heat*100,cmap='viridis',vmin=55,vmax=75)
axes[1].set_xticks(range(len(WINDOWS)),WINDOWS); axes[1].set_yticks(range(len(WINDOWS)),WINDOWS)
axes[1].set_xlabel('audio window (s)'); axes[1].set_ylabel('face window (s)')
axes[1].set_title('Late fusion accuracy (%)')
for i in range(len(WINDOWS)):
    for j in range(len(WINDOWS)):
        axes[1].text(j,i,f"{heat[i,j]*100:.0f}",ha='center',va='center',color='white',fontsize=8)
fig.colorbar(im,ax=axes[1])
# cost: latency = window; classifier updates at stride .25s constant;
# feature cost per decision if recomputed naive vs incremental (rolling)
axes[2].plot(WINDOWS,WINDOWS,'o-',label='decision latency (s)')
axes[2].plot(WINDOWS,[w/0.25 for w in WINDOWS],'s-',label='naive recompute (x stride units)')
axes[2].plot(WINDOWS,[1]*len(WINDOWS),'^-',label='incremental rolling (x)')
axes[2].set_xlabel('window (s)'); axes[2].set_title('Cost vs window'); axes[2].legend(); axes[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig('/home/hatch/workspace/mimic-harness/window_experiments.png',dpi=150)
print('plot saved')
