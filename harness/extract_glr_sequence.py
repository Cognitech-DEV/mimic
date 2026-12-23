"""Full-window GLR landmark extraction, center crop, every 2nd frame
(same frames as blendshape timeseries ~15fps). Parallel, checkpointed."""
import pathlib, time, os
import numpy as np, cv2
ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
OUT = ROOT/'glr_sequence'; OUT.mkdir(exist_ok=True)

def work(clip_names):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(ROOT/'glr/model_fp16.tflite'), num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]['index']
    outs = [d['index'] for d in it.get_output_details()]
    done=0; t_glr=0.0; nfr=0
    for name in clip_names:
        dst = OUT/(pathlib.Path(name).stem+'.npz')
        if dst.exists(): continue
        cap=cv2.VideoCapture(str(ROOT/'data/clips'/name))
        lms=[]; vars_=[]; idx=0
        while True:
            ok,f=cap.read()
            if not ok: break
            idx+=1
            if idx%2: continue
            h,w=f.shape[:2]; side=min(h,w)
            crop=f[(h-side)//2:(h-side)//2+side,(w-side)//2:(w-side)//2+side]
            img=cv2.cvtColor(cv2.resize(crop,(448,448)),cv2.COLOR_BGR2RGB)
            t0=time.time(); it.set_tensor(inp,img[None]); it.invoke()
            lms.append(it.get_tensor(outs[0])[0]); vars_.append(it.get_tensor(outs[1])[0])
            t_glr+=time.time()-t0; nfr+=1
        cap.release()
        np.savez_compressed(dst, lm=np.array(lms,dtype=np.float32), var=np.array(vars_,dtype=np.float32))
        done+=1
        if done%20==0: print(os.getpid(),done,'glr ms/fr',round(t_glr/max(nfr,1)*1000,1),flush=True)
    return done, t_glr, nfr

if __name__=='__main__':
    from multiprocessing import Pool
    clips=sorted(p.name for p in (ROOT/'data/clips').glob('01-01-*.mp4'))
    chunks=[clips[i::4] for i in range(4)]
    t0=time.time()
    with Pool(4) as pool:
        res=pool.map(work,chunks)
    print('TOTAL',res,'wall s',round(time.time()-t0,1))
