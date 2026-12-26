"""System-level evaluation harness (development compass).

Simulates the app pipeline end-to-end on local RAVDESS time series:
streaming decisions every 0.25 s, face 3 s / audio 4 s voiced windows,
late fusion, cold-start progression, modality dropout robustness.
Outputs metrics CSV + plots to results/system-eval (repo copy made by
the caller). Aggregate metrics only; dataset stays local.
"""
import collections, csv, json, math, os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sensory_metrics import sensory_summary  # noqa: E402

# Harness data tree: $MIMIC_HARNESS, else ../../mimic-harness relative
# to this script (fresh-clone runnable, no absolute local paths).
ROOT = pathlib.Path(os.environ.get(
    'MIMIC_HARNESS',
    pathlib.Path(__file__).resolve().parent / '..' / '..' / 'mimic-harness'))
z = np.load(ROOT/'fixtures/timeseries.npz', allow_pickle=True)
data = z['data'][0]; names = list(z['names'])
FEAT = ["mouthSmileLeft","mouthSmileRight","mouthFrownLeft","mouthFrownRight","browDownLeft","browDownRight","browInnerUp","browOuterUpLeft","browOuterUpRight","eyeWideLeft","eyeWideRight","noseSneerLeft","noseSneerRight","jawOpen","mouthPressLeft","mouthPressRight","cheekSquintLeft","cheekSquintRight","mouthStretchLeft","mouthStretchRight","eyeSquintLeft","eyeSquintRight","mouthUpperUpLeft","mouthUpperUpRight","mouthLowerDownLeft","mouthLowerDownRight","mouthDimpleLeft","mouthDimpleRight"]
IDX = [names.index(f) for f in FEAT]
def exp(r): return 'NEUTRAL' if r['emotion']=='CALM' else r['emotion']
rows = list(data.values())
base_f, base_a = {}, {}
for a in sorted({r['actor'] for r in rows}):
    sel=[r for r in rows if r['actor']==a and r['emotion'] in ('NEUTRAL','CALM')]
    base_f[a]=np.mean([r['face'][:,IDX].mean(axis=0) for r in sel],axis=0)
    base_a[a]=np.mean([r['audio'].mean(axis=0) for r in sel],axis=0)

def face_feat(r, t_end, W=3.0):
    n_end = min(len(r['face']), int(t_end*r['fps']))
    n = max(1,int(W*r['fps'])); seg = r['face'][max(0,n_end-n):n_end,IDX]
    if len(seg)==0: seg = r['face'][:1,IDX]
    cal = np.clip(seg - base_f[r['actor']], 0, None)
    return np.concatenate([cal.mean(axis=0), cal.max(axis=0)])
def audio_feat(r, t_end, W=4.0):
    n_end = min(len(r['audio']), int(t_end/r['audio_hop_s']))
    n = max(2,int(W/r['audio_hop_s'])); seg = r['audio'][max(0,n_end-n):n_end].copy()
    if len(seg)<2: seg = r['audio'][:2].copy()
    seg[:,0]-=base_a[r['actor']][0]; seg[:,1]-=base_a[r['actor']][1]
    return np.concatenate([seg.mean(axis=0), seg.std(axis=0),
                           np.percentile(seg,90,axis=0)-np.percentile(seg,10,axis=0)])
def duration(r): return len(r['face'])/r['fps']

# Train final-window classifiers LOAO, then stream test clips.
TIMES = [0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0]
labels = sorted({exp(r) for r in rows})
def stream_probs(drop_face=False, drop_audio=False, collect=False):
    """Returns {t: accuracy} streaming curve + final per-class counts.
    With collect=True also returns per-clip sensory segments
    (sensory_metrics input format) for the fused decisions."""
    correct = collections.Counter(); total = collections.Counter()
    final = collections.defaultdict(lambda:[0,0])
    segments = []
    for held in sorted({r['actor'] for r in rows}):
        tr=[r for r in rows if r['actor']!=held]; te=[r for r in rows if r['actor']==held]
        clf_f=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
        clf_f.fit([face_feat(r,duration(r)) for r in tr],[exp(r) for r in tr])
        clf_a=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
        clf_a.fit([audio_feat(r,duration(r)) for r in tr],[exp(r) for r in tr])
        for r in te:
            seg = {'true_label': exp(r), 't_start': 0.0,
                   't_end': duration(r), 'steps': []}
            for t in TIMES:
                if t > duration(r)+0.01: continue
                pf = clf_f.predict_proba([face_feat(r,t)])[0]
                pa = clf_a.predict_proba([audio_feat(r,t)])[0]
                s={}
                for lab in labels:
                    lf = math.log(max(pf[list(clf_f.classes_).index(lab)],1e-6))
                    la = math.log(max(pa[list(clf_a.classes_).index(lab)],1e-6))
                    s[lab] = (0 if drop_face else 0.7*lf) + (0 if drop_audio else 0.3*la)
                pred = max(s,key=s.get)
                if collect:
                    mx = max(s.values())
                    ex = {k: math.exp(v-mx) for k,v in s.items()}
                    zsum = sum(ex.values())
                    seg['steps'].append(
                        {'t': t, 'pred_label': pred,
                         'probs': {k: v/zsum for k,v in ex.items()}})
                total[t]+=1; correct[t]+= pred==exp(r)
                if t==max(x for x in TIMES if x<=duration(r)+0.01):
                    final[exp(r)][1]+=1; final[exp(r)][0]+= pred==exp(r)
            if collect and seg['steps']:
                segments.append(seg)
    curve = {t: correct[t]/total[t] for t in TIMES if total[t]}
    if collect:
        return curve, final, segments
    return curve, final

full, final, segments = stream_probs(collect=True)
sensory = sensory_summary(segments)
print('sensory', {k: (round(v,4) if isinstance(v,float) else v)
                  for k,v in sensory.items()})
face_only,_ = stream_probs(drop_audio=True)
audio_only,_ = stream_probs(drop_face=True)
print('streaming curve', {k:round(v,3) for k,v in full.items()})
print('face only final', round(list(face_only.values())[-1],3),
      'audio only final', round(list(audio_only.values())[-1],3))
for k in sorted(final): print(k, final[k])

out = ROOT/'system_eval_results'; out.mkdir(exist_ok=True)
with open(out/'system_eval.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['metric','value'])
    for t,v in full.items(): w.writerow([f'streaming_accuracy_t{t}s',round(v,4)])
    w.writerow(['face_only_accuracy',round(list(face_only.values())[-1],4)])
    w.writerow(['audio_only_accuracy',round(list(audio_only.values())[-1],4)])
    for k in sorted(final):
        w.writerow([f'recall_{k}',round(final[k][0]/final[k][1],4)])
    for k,v in sensory.items():
        w.writerow([f'sensory_{k}',round(v,4) if isinstance(v,float) else v])
fig,axes=plt.subplots(1,2,figsize=(12,4.2))
axes[0].plot(list(full),[v*100 for v in full.values()],'o-',label='fused')
axes[0].plot(list(face_only),[v*100 for v in face_only.values()],'s--',label='face only')
axes[0].plot(list(audio_only),[v*100 for v in audio_only.values()],'^--',label='audio only')
axes[0].set_xlabel('time from clip start (s)'); axes[0].set_ylabel('accuracy (%)')
axes[0].set_title('Cold-start streaming accuracy'); axes[0].legend(); axes[0].grid(alpha=.3)
ks=sorted(final)
axes[1].bar(ks,[final[k][0]/final[k][1]*100 for k in ks])
axes[1].set_ylabel('recall (%)'); axes[1].set_title('Final per-class recall')
plt.tight_layout(); plt.savefig(out/'system_eval.png',dpi=150)
print('saved',out)
