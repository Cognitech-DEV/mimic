"""Validation v2 extraction: CREMA-D actors 1011-1020 (untouched).
GLR landmarks (center crop, every 2nd frame, fp16) + solver + audio
features, same protocol as v1. Checkpointed per clip."""
import pathlib, time, os, json
import numpy as np
ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
EMO = {'ANG':'ANGRY','DIS':'DISGUST','FEA':'FEAR','HAP':'HAPPY','NEU':'NEUTRAL','SAD':'SAD'}
ACTORS = list(range(1011, 1016))  # v2 subset pre-registered; 1016-1020 reserved
clips = sorted(p.name for p in (ROOT/'crema-d/VideoFlash').glob('*.flv')
               if int(p.name.split('_')[0]) in ACTORS)
meta = [{'file': c, 'actor': int(c.split('_')[0]),
         'emotion': EMO[c.split('_')[2]], 'intensity': c.split('_')[3].split('.')[0]}
        for c in clips]
json.dump(meta, open(ROOT/'fixtures/cremad_v2_meta.json','w'))
print('clips', len(meta), flush=True)

def work(names):
    import cv2
    from ai_edge_litert.interpreter import Interpreter
    out = ROOT/'cremad_v2_glr_sequence'; out.mkdir(exist_ok=True)
    it = Interpreter(model_path=str(ROOT/'glr/model_fp16.tflite'), num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]['index']
    outs = [d['index'] for d in it.get_output_details()]
    done = 0
    for name in names:
        dst = out/(pathlib.Path(name).stem+'.npz')
        if dst.exists():
            done += 1; continue
        cap = cv2.VideoCapture(str(ROOT/'crema-d/VideoFlash'/name))
        lms, vs, idx = [], [], 0
        while True:
            ok, f = cap.read()
            if not ok: break
            idx += 1
            if idx % 2: continue
            h, w = f.shape[:2]; side = min(h, w)
            crop = f[(h-side)//2:(h-side)//2+side, (w-side)//2:(w-side)//2+side]
            img = cv2.cvtColor(cv2.resize(crop, (448,448)), cv2.COLOR_BGR2RGB)
            it.set_tensor(inp, img[None]); it.invoke()
            lms.append(it.get_tensor(outs[0])[0]); vs.append(it.get_tensor(outs[1])[0])
        cap.release()
        np.savez_compressed(dst, lm=np.array(lms, dtype=np.float32),
                            var=np.array(vs, dtype=np.float32))
        done += 1
        if done % 50 == 0: print(os.getpid(), done, flush=True)
    return done

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(4) as pool:
        print(pool.map(work, [clips[i::4] for i in range(4)]), flush=True)
    # solve
    from batch_solver import BatchSolver
    s = BatchSolver(); rp = []
    out = ROOT/'cremad_v2_glr_solved'; out.mkdir(exist_ok=True)
    for i, name in enumerate(clips):
        dst = out/(pathlib.Path(name).stem+'.npz')
        if dst.exists(): continue
        z = np.load(ROOT/'cremad_v2_glr_sequence'/(pathlib.Path(name).stem+'.npz'))
        if len(z['lm']) == 0:
            np.savez_compressed(dst, cold=np.zeros((1,383), dtype=np.float32)); continue
        cold, r = s.solve_batch(z['lm'], z['var'], iters=4); rp.append(r.mean())
        np.savez_compressed(dst, cold=cold.astype(np.float32))
        if i % 100 == 0: print('solve', i, flush=True)
    print('reproj', round(float(np.mean(rp)),2) if rp else None, flush=True)
    # audio (identical feature fn to extract_cremad_audio.py)
    import librosa
    def features(wav):
        y, sr = librosa.load(str(wav), sr=16000)
        yt, _ = librosa.effects.trim(y, top_db=30)
        if len(yt) < sr//2: yt = y
        f0 = librosa.yin(yt, fmin=60, fmax=500, sr=sr)
        rms = librosa.feature.rms(y=yt)[0]
        voiced = rms > np.percentile(rms, 40)
        f0v = f0[voiced] if voiced.sum() > 5 else f0
        cent = librosa.feature.spectral_centroid(y=yt, sr=sr)[0]
        roll = librosa.feature.spectral_rolloff(y=yt, sr=sr)[0]
        zcr = librosa.feature.zero_crossing_rate(y=yt)[0]
        mfcc = librosa.feature.mfcc(y=yt, sr=sr, n_mfcc=13)
        def stats(a): return [float(np.mean(a)), float(np.std(a)), float(np.percentile(a,90)-np.percentile(a,10))]
        feats = [float(np.log(np.median(f0v)+1)), float(np.std(np.log(f0v+1))),
                 float(np.percentile(f0v,90)/max(np.percentile(f0v,10),1))]
        feats += stats(np.log(rms+1e-6)); feats += stats(cent/1000); feats += stats(roll/1000); feats += stats(zcr)
        feats += [float(np.mean(m)) for m in mfcc[1:]] + [float(np.std(m)) for m in mfcc[1:5]]
        feats += [len(yt)/sr, float(voiced.mean())]
        return feats
    rows = []
    for c in meta:
        wav = ROOT/'crema-d/AudioWAV'/(pathlib.Path(c['file']).stem+'.wav')
        rows.append({'file': c['file'], 'emotion': c['emotion'],
                     'actor': c['actor'], 'x': features(wav)})
        if len(rows) % 100 == 0: print('audio', len(rows), flush=True)
    json.dump(rows, open(ROOT/'fixtures/cremad_v2_audio.json','w'))
    print('DONE wall s', round(time.time()-t0,1), flush=True)
