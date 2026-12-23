"""Pair4 extraction: CREMA-D 1016-1020 GLR+audio (validation, untouched),
CREMA-D 1011-1020 + RAVDESS blendshape mean/peak + pose/gaze L2 raw.
Checkpointed per clip. Local only."""
import pathlib, time, os, json
import numpy as np
ROOT = pathlib.Path('.')
EMO = {'ANG':'ANGRY','DIS':'DISGUST','FEA':'FEAR','HAP':'HAPPY','NEU':'NEUTRAL','SAD':'SAD'}
VAL = list(range(1016, 1021))
clips = sorted(p.name for p in (ROOT/'crema-d/VideoFlash').glob('*.flv')
               if int(p.name.split('_')[0]) in VAL)
meta = [{'file': c, 'actor': int(c.split('_')[0]),
         'emotion': EMO[c.split('_')[2]], 'intensity': c.split('_')[3].split('.')[0]}
        for c in clips]
json.dump(meta, open(ROOT/'fixtures/cremad_val_meta.json','w'))
print('val clips', len(meta), flush=True)

def glr_work(names):
    import cv2
    from ai_edge_litert.interpreter import Interpreter
    out = ROOT/'cremad_val_glr_sequence'; out.mkdir(exist_ok=True)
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
        if done % 50 == 0: print('glr', os.getpid(), done, flush=True)
    return done

def mp_work(jobs):
    """jobs: list of (path, dst) ; blendshape mean/peak + pose/gaze aggregates"""
    import cv2, mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ROOT/'data/face_landmarker.task')),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    lm = vision.FaceLandmarker.create_from_options(opts)
    done = 0
    for path, dst in jobs:
        if pathlib.Path(dst).exists():
            done += 1; continue
        cap = cv2.VideoCapture(path)
        bs, pose, gaze, idx = [], [], [], 0
        while True:
            ok, f = cap.read()
            if not ok: break
            idx += 1
            if idx % 2: continue
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            r = lm.detect(img)
            if not r.face_blendshapes: continue
            bs.append([c.score for c in r.face_blendshapes[0]])
            names = [c.category_name for c in r.face_blendshapes[0]]
            if r.facial_transformation_matrixes:
                M = np.array(r.facial_transformation_matrixes[0]).reshape(4,4)
                # rotation part -> yaw/pitch/roll approx
                R = M[:3,:3]
                pitch = np.arctan2(-R[2,1], R[2,2]); yaw = np.arctan2(R[2,0], np.hypot(R[2,1],R[2,2]))
                roll = np.arctan2(-R[1,0], R[0,0])
                pose.append([yaw, pitch, roll, M[0,3], M[1,3], M[2,3]])
            if r.face_landmarks:
                P = np.array([[p.x,p.y,p.z] for p in r.face_landmarks[0]])
                # iris centers 468/473 vs eye corners -> gaze offset approx
                def eye(c, a, b):
                    mid = (P[a]+P[b])/2; wdt = np.linalg.norm(P[a]-P[b])+1e-9
                    return (P[c]-mid)/wdt
                gaze.append(np.concatenate([eye(468,33,133), eye(473,362,263)]))
        cap.release()
        if bs:
            B = np.array(bs)
            out = dict(names=names, mean=B.mean(0), peak=B.max(0), std=B.std(0),
                       frames=len(B))
            if pose:
                Po = np.array(pose)
                out.update(pose_mean=Po.mean(0), pose_std=Po.std(0), pose_range=Po.max(0)-Po.min(0))
            if gaze:
                G = np.array(gaze)
                out.update(gaze_mean=G.mean(0), gaze_std=G.std(0))
            np.savez_compressed(dst, **out)
        done += 1
        if done % 100 == 0: print('mp', os.getpid(), done, flush=True)
    return done

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(4) as pool:
        print('glr', pool.map(glr_work, [clips[i::4] for i in range(4)]), flush=True)
    from batch_solver import BatchSolver
    s = BatchSolver(); rp = []
    out = ROOT/'cremad_val_glr_solved'; out.mkdir(exist_ok=True)
    for i, name in enumerate(clips):
        dst = out/(pathlib.Path(name).stem+'.npz')
        if dst.exists(): continue
        z = np.load(ROOT/'cremad_val_glr_sequence'/(pathlib.Path(name).stem+'.npz'))
        if len(z['lm']) == 0:
            np.savez_compressed(dst, cold=np.zeros((1,383), dtype=np.float32)); continue
        cold, r = s.solve_batch(z['lm'], z['var'], iters=4); rp.append(r.mean())
        np.savez_compressed(dst, cold=cold.astype(np.float32))
    print('reproj', round(float(np.mean(rp)),2) if rp else None, flush=True)
    # audio val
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
        rows.append({'file': c['file'], 'emotion': c['emotion'], 'actor': c['actor'], 'x': features(wav)})
    json.dump(rows, open(ROOT/'fixtures/cremad_val_audio.json','w'))
    print('audio done', flush=True)
    # mediapipe: RAVDESS all + CREMA 1011-1020
    jobs = []
    (ROOT/'mp_ravdess').mkdir(exist_ok=True); (ROOT/'mp_cremad').mkdir(exist_ok=True)
    for p in sorted((ROOT/'data/clips').glob('*.mp4')):
        jobs.append((str(p), str(ROOT/'mp_ravdess'/(p.stem+'.npz'))))
    for p in sorted((ROOT/'crema-d/VideoFlash').glob('*.flv')):
        if 1011 <= int(p.name.split('_')[0]) <= 1020:
            jobs.append((str(p), str(ROOT/'mp_cremad'/(p.stem+'.npz'))))
    print('mp jobs', len(jobs), flush=True)
    with Pool(4) as pool:
        print('mp', pool.map(mp_work, [jobs[i::4] for i in range(4)]), flush=True)
    print('DONE wall s', round(time.time()-t0,1), flush=True)
