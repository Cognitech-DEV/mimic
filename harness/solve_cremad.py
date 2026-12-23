import pathlib,time,json
import numpy as np
ROOT=pathlib.Path('/home/hatch/workspace/mimic-harness')
OUT=ROOT/'cremad_glr_solved'; OUT.mkdir(exist_ok=True)
from batch_solver import BatchSolver
s=BatchSolver(); rp=[]
clips=[c['file'] for c in json.load(open(ROOT/'fixtures/cremad_blendshapes.json'))['clips']]
for i,name in enumerate(clips):
    dst=OUT/(pathlib.Path(name).stem+'.npz')
    if dst.exists(): continue
    z=np.load(ROOT/'cremad_glr_sequence'/(pathlib.Path(name).stem+'.npz'))
    if len(z['lm'])==0:
        np.savez_compressed(dst,cold=np.zeros((1,383),dtype=np.float32)); continue
    cold,r=s.solve_batch(z['lm'],z['var'],iters=4); rp.append(r.mean())
    np.savez_compressed(dst,cold=cold.astype(np.float32))
    if i%100==0: print(i,flush=True)
print('done reproj mean',round(float(np.mean(rp)),2) if rp else None)
