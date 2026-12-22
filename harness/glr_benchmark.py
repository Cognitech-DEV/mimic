"""GLR precision benchmark: fp32 vs fp16 vs int8 (weight-only).

Frames sampled from local RAVDESS clips (evaluation only, no data
redistributed). Metrics: model size, landmark deviation vs fp32
reference (pixels at 448 input), CPU latency on this host (relative).
"""
import csv, json, pathlib, time
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ai_edge_litert.interpreter import Interpreter

ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
clips = sorted((ROOT/'data/clips').glob('01-01-*.mp4'))[::8]  # 60 clips
frames = []
for c in clips:
    cap = cv2.VideoCapture(str(c)); cap.set(cv2.CAP_PROP_POS_FRAMES, 45)
    ok, f = cap.read(); cap.release()
    if not ok: continue
    h, w = f.shape[:2]; side = min(h, w)
    crop = f[(h-side)//2:(h-side)//2+side, (w-side)//2:(w-side)//2+side]
    frames.append(cv2.cvtColor(cv2.resize(crop, (448,448)), cv2.COLOR_BGR2RGB))
print('frames', len(frames))

results = {}
outputs = {}
for name in ['fp32','fp16','int8']:
    path = ROOT/f'glr/model_{name}.tflite'
    it = Interpreter(model_path=str(path), num_threads=4)
    it.allocate_tensors()
    inp = it.get_input_details()[0]['index']
    outs = [d['index'] for d in it.get_output_details()]
    # warmup
    it.set_tensor(inp, frames[0][None]); it.invoke()
    lat = []; preds = []
    for f in frames:
        t0 = time.time()
        it.set_tensor(inp, f[None]); it.invoke()
        lat.append((time.time()-t0)*1000)
        preds.append(it.get_tensor(outs[0])[0].copy())
    outputs[name] = np.array(preds)
    results[name] = {'size_mb': path.stat().st_size/1e6,
                     'latency_ms_mean': float(np.mean(lat)),
                     'latency_ms_p50': float(np.median(lat))}
ref = outputs['fp32']
for name in ['fp16','int8']:
    dev = np.linalg.norm(outputs[name]-ref, axis=2)  # px per landmark
    results[name].update({'dev_px_mean': float(dev.mean()),
                          'dev_px_p95': float(np.percentile(dev,95)),
                          'dev_px_max': float(dev.max())})
results['fp32'].update({'dev_px_mean':0.0,'dev_px_p95':0.0,'dev_px_max':0.0})
print(json.dumps(results, indent=1))

out = ROOT/'glr_results'; out.mkdir(exist_ok=True)
with open(out/'glr_precision_benchmark.csv','w',newline='') as fh:
    w = csv.writer(fh); w.writerow(['precision','size_mb','latency_ms_mean','latency_ms_p50','dev_px_mean','dev_px_p95','dev_px_max'])
    for k,v in results.items():
        w.writerow([k, round(v['size_mb'],2), round(v['latency_ms_mean'],1), round(v['latency_ms_p50'],1),
                    round(v['dev_px_mean'],4), round(v['dev_px_p95'],4), round(v['dev_px_max'],3)])
fig, axes = plt.subplots(1,3,figsize=(15,4.2))
names = ['fp32','fp16','int8']
axes[0].bar(names,[results[n]['size_mb'] for n in names]); axes[0].set_ylabel('MB'); axes[0].set_title('Model size')
axes[1].bar(names,[results[n]['latency_ms_mean'] for n in names]); axes[1].set_ylabel('ms/frame'); axes[1].set_title('CPU latency (host, 4 threads)')
axes[2].bar(['fp16','int8'],[results[n]['dev_px_mean'] for n in ['fp16','int8']],label='mean')
axes[2].bar(['fp16','int8'],[results[n]['dev_px_p95'] for n in ['fp16','int8']],alpha=.5,label='p95')
axes[2].set_ylabel('px @448'); axes[2].set_title('Landmark deviation vs fp32'); axes[2].legend()
plt.tight_layout(); plt.savefig(out/'glr_precision_benchmark.png',dpi=150)
print('saved', out)
