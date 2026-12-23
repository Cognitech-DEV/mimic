"""Academic GNM full-window + E2 keyframe + E3 warm/reduced evaluation.
Protocol identical to E1/T2: GB cal in-fold select 200, leave-self-out
neutral calibration on level (mean) block, audio fusion sweep."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, math, pathlib, time
from sklearn.ensemble import HistGradientBoostingClassifier
ROOT=pathlib.Path('/home/hatch/workspace/mimic-harness')
EMO={"01":"NEUTRAL","02":"NEUTRAL","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}
labels=["ANGRY","DISGUST","FEAR","HAPPY","NEUTRAL","SAD","SURPRISE"]
audio=json.load(open(ROOT/'fixtures/audio_loao_probs.json')); clips=sorted(audio)
y=np.array([EMO[c.split('-')[2]] for c in clips])
actors=np.array([int(c.split('-')[6].split('.')[0]) for c in clips])

def load_seq(kind='cold'):
    seqs=[]
    for c in clips:
        z=np.load(ROOT/'glr_sequence_solved'/(pathlib.Path(c).stem+'.npz'))
        seqs.append(z[kind].astype(np.float64))
    return seqs

def feats_A(seqs, idxs=None):
    rows=[]
    for i,S in enumerate(seqs):
        if idxs is not None: S=S[idxs[i]]
        rows.append(np.concatenate([S.mean(0),np.abs(S).max(0)]))
    return np.array(rows)

def feats_B(seqs):
    rows=[]
    for S in seqs:
        d=np.diff(S,axis=0)
        t=np.arange(len(S))
        slope=np.array([np.polyfit(t,S[:,j],1)[0] for j in range(S.shape[1])])
        rows.append(np.concatenate([S.mean(0),np.abs(S).max(0),S.std(0),
            S.max(0)-S.min(0),np.abs(d).mean(0),np.abs(d).max(0),slope,
            np.percentile(S,75,axis=0)-np.percentile(S,25,axis=0),
            np.abs(S).argmax(0)/max(len(S)-1,1)]))
    return np.array(rows)

def evaluate(X, level_dim=383, k=200):
    Xc=X.copy()
    for a in sorted(set(actors)):
        neu=np.where((actors==a)&(y=='NEUTRAL'))[0]
        for i in np.where(actors==a)[0]:
            m=(X[neu,:level_dim].sum(0)-X[i,:level_dim])/(len(neu)-1) if y[i]=='NEUTRAL' else X[neu,:level_dim].mean(0)
            Xc[i,:level_dim]-=m
    probs={}
    for held in sorted(set(actors)):
        tr,te=actors!=held,actors==held
        sel=np.argsort(-Xc[tr].var(0))[:k]
        clf=HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=15)
        clf.fit(Xc[tr][:,sel],y[tr])
        for i,p in zip(np.where(te)[0],clf.predict_proba(Xc[te][:,sel])):
            probs[int(i)]=(list(clf.classes_),p.tolist())
    face=float(np.mean([max(probs[i][0],key=lambda l:probs[i][1][probs[i][0].index(l)])==y[i] for i in range(len(y))]))
    out={'face':round(face,4),'fusion':{}}
    for wf in [0.4,0.5,0.6]:
        cor=0; per={}
        for i,c in enumerate(clips):
            fc,fp=probs[i]; ac,ap=audio[c]
            s={l:wf*math.log(max(fp[fc.index(l)],1e-6))+(1-wf)*math.log(max(ap[ac.index(l)],1e-6)) for l in labels}
            pred=max(s,key=s.get); cor+=pred==y[i]
            per.setdefault(y[i],[0,0]); per[y[i]][1]+=1; per[y[i]][0]+=pred==y[i]
        out['fusion'][str(wf)]=round(cor/len(y),4)
        if wf==0.4: out['per_class_w0.4']={kk:f"{v[0]}/{v[1]}" for kk,v in sorted(per.items())}
    return out

if __name__=='__main__':
    import sys
    seqs=load_seq('cold')
    print('seq lens',np.mean([len(s) for s in seqs]),flush=True)
    print('GNM full-window A mean+peak',json.dumps(evaluate(feats_A(seqs))),flush=True)
    print('GNM full-window B dynamics',json.dumps(evaluate(feats_B(seqs))),flush=True)
    warm=load_seq('warm')
    print('E3 warm-start A',json.dumps(evaluate(feats_A(warm))),flush=True)
    # E2 keyframe: blendshape change-rate trigger
    z=np.load(ROOT/'fixtures/timeseries.npz',allow_pickle=True); ts=z['data'][0]
    for frac in [0.25,0.5]:
        idxs=[]
        for i,c in enumerate(clips):
            bs=ts[c]['face'].astype(np.float64)
            n=min(len(bs),len(seqs[i]))
            ch=np.zeros(n); ch[1:]=np.abs(np.diff(bs[:n],axis=0)).mean(1)
            keep=max(3,int(round(n*frac)))
            idx=np.sort(np.argsort(-ch)[:keep])
            idxs.append(idx)
        print(f'E2 keyframe {frac}',json.dumps(evaluate(feats_A(seqs,idxs))),flush=True)
