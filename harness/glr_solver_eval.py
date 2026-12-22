"""Validate solver: reprojection error + emotion LOAO from expression
coefficients vs MediaPipe blendshape baseline (51.5%)."""
import collections, csv, pathlib, time
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ai_edge_litert.interpreter import Interpreter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from glr_expression_solver import GlrExpressionSolver

ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
EMO = {"01":"NEUTRAL","02":"CALM","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}
it = Interpreter(model_path=str(ROOT/'glr/model_fp16.tflite'), num_threads=4)
it.allocate_tensors()
inp = it.get_input_details()[0]['index']
outs = [d['index'] for d in it.get_output_details()]
solver = GlrExpressionSolver()
print('free dims', solver.free.sum())
rows=[]; reprojs=[]; t_solve=[]
import os, pickle
CACHE=ROOT/'glr_solver_results/landmarks_cache.pkl'
cache=pickle.load(open(CACHE,'rb')) if CACHE.exists() else {}
for mp4 in sorted((ROOT/'data/clips').glob('01-01-*.mp4')):
    p=mp4.stem.split('-')
    cap=cv2.VideoCapture(str(mp4)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    coeffs=[]
    for fi in [n//4, n//2, 3*n//4]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok,f=cap.read()
        if not ok: continue
        h,w=f.shape[:2]; side=min(h,w)
        crop=f[(h-side)//2:(h-side)//2+side,(w-side)//2:(w-side)//2+side]
        img=cv2.cvtColor(cv2.resize(crop,(448,448)),cv2.COLOR_BGR2RGB)
        key=(mp4.name,fi)
        if key in cache: lm,var=cache[key]
        else:
            it.set_tensor(inp,img[None]); it.invoke()
            lm=it.get_tensor(outs[0])[0]; var=it.get_tensor(outs[1])[0]
            cache[key]=(lm,var)
        t0=time.time(); c,rp=solver.solve(lm,var); t_solve.append(time.time()-t0)
        coeffs.append(c); reprojs.append(rp)
    cap.release()
    if coeffs:
        C=np.array(coeffs)
        rows.append({'emotion':'NEUTRAL' if EMO[p[2]]=='CALM' else EMO[p[2]],
                     'actor':int(p[6]),'feat':np.concatenate([C.mean(0),np.abs(C).max(0)])})
pickle.dump(cache,open(CACHE,'wb'))
print('clips',len(rows),'reproj px mean',round(float(np.mean(reprojs)),2),
      'p95',round(float(np.percentile(reprojs,95)),2),
      'solve ms',round(float(np.mean(t_solve))*1000,1))
# LOAO with PCA-ish feature selection: top-variance dims
X=np.array([r['feat'] for r in rows]); y=np.array([r['emotion'] for r in rows])
actors=np.array([r['actor'] for r in rows])
for k in [50,100,200,766]:
    sel=np.argsort(-X.var(0))[:k]
    cor=0; per=collections.defaultdict(lambda:[0,0])
    for held in sorted(set(actors)):
        tr,te=actors!=held,actors==held
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
        clf.fit(X[tr][:,sel],y[tr]); pred=clf.predict(X[te][:,sel])
        cor+=(pred==y[te]).sum()
        for a,b in zip(y[te],pred): per[a][1]+=1; per[a][0]+=a==b
    print('dims',k,'LOAO',round(cor/len(y),4), {a:per[a] for a in sorted(per)} if k==100 else '')
out=ROOT/'glr_solver_results'; out.mkdir(exist_ok=True)
np.savez(out/'expression_features.npz',X=X,y=y,actors=actors)
print('saved',out)
