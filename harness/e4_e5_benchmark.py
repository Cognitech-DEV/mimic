"""E4 XNNPACK delegate + E5 fp16 asset: GLR latency/deviation on host.
Configs: fp32/fp16 x XNNPACK on/off x threads 1/4, interleaved rounds
to mitigate host contention. Deviation vs fp32 no-delegate reference.
Host CPU numbers are relative only; phone fps unverified."""
import csv, json, pathlib, time
import numpy as np, cv2
from ai_edge_litert.interpreter import Interpreter, OpResolverType
ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
clips = sorted((ROOT/'data/clips').glob('01-01-*.mp4'))[::8][:30]
frames = []
for c in clips:
    cap = cv2.VideoCapture(str(c)); cap.set(cv2.CAP_PROP_POS_FRAMES, 45)
    ok, f = cap.read(); cap.release()
    if not ok: continue
    h, w = f.shape[:2]; side = min(h, w)
    crop = f[(h-side)//2:(h-side)//2+side, (w-side)//2:(w-side)//2+side]
    frames.append(cv2.cvtColor(cv2.resize(crop,(448,448)), cv2.COLOR_BGR2RGB))
print('frames', len(frames), flush=True)

CONFIGS = [(prec, xnn, th) for prec in ['fp32','fp16'] for xnn in [False,True] for th in [1,4]]
interp = {}
for prec, xnn, th in CONFIGS:
    it = Interpreter(model_path=str(ROOT/f'glr/model_{prec}.tflite'), num_threads=th,
                     experimental_op_resolver_type=OpResolverType.AUTO if xnn
                     else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    inp = it.get_input_details()[0]['index']
    outs = [d['index'] for d in it.get_output_details()]
    it.set_tensor(inp, frames[0][None]); it.invoke()
    interp[(prec,xnn,th)] = (it, inp, outs)

lat = {c: [] for c in CONFIGS}; preds = {}
for rnd in range(3):
    for cfg in CONFIGS:
        it, inp, outs = interp[cfg]
        for f in frames:
            t0 = time.perf_counter()
            it.set_tensor(inp, f[None]); it.invoke()
            lat[cfg].append((time.perf_counter()-t0)*1000)
        if rnd == 0:
            preds[cfg] = np.array([ (it.set_tensor(inp,f[None]), it.invoke(),
                                     it.get_tensor(outs[0])[0].copy())[2] for f in frames])
    print('round', rnd, flush=True)

ref = preds[('fp32',False,4)]
rows = []
for prec, xnn, th in CONFIGS:
    dev = np.linalg.norm(preds[(prec,xnn,th)]-ref, axis=2)
    row = {'precision': prec, 'xnnpack': xnn, 'threads': th,
           'size_mb': round((ROOT/f'glr/model_{prec}.tflite').stat().st_size/1e6,2),
           'latency_ms_median': round(float(np.median(lat[(prec,xnn,th)])),1),
           'latency_ms_mean': round(float(np.mean(lat[(prec,xnn,th)])),1),
           'dev_px_mean': round(float(dev.mean()),4),
           'dev_px_p95': round(float(np.percentile(dev,95)),4),
           'dev_px_max': round(float(dev.max()),3)}
    rows.append(row); print(row, flush=True)
json.dump(rows, open(ROOT/'e4_e5_results.json','w'), indent=1)
with open(ROOT/'e4_e5_benchmark.csv','w',newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('saved')
