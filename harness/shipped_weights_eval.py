"""Shipped-weights validation: APK emotion_classifier.json (CREMA-D-only
blendshape logreg, trained actors 1011-1015) evaluated zero-tuning on
fresh CREMA-D actors 1021-1025. Same extraction protocol as pair4
(MediaPipe FaceLandmarker, every 2nd frame, blendshape mean+peak).
Face only: shipped learned weights are face-only; voice in app is
rule-based, no learned audio/fusion weights shipped."""
import pathlib, json, os
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
EMO = {'ANG':'ANGRY','DIS':'DISGUST','FEA':'FEAR','HAP':'HAPPY','NEU':'NEUTRAL','SAD':'SAD'}
ACTORS = list(range(1021, 1026))
clips = sorted(p.name for p in (ROOT/'crema-d/VideoFlash').glob('*.flv')
               if int(p.name.split('_')[0]) in ACTORS)

def mp_work(names):
    os.environ.setdefault('LD_LIBRARY_PATH', str(ROOT/'egl-libs'))
    import cv2, mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ROOT/'data/face_landmarker.task')),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True)
    lm = vision.FaceLandmarker.create_from_options(opts)
    out = ROOT/'mp_cremad_shipped_val'; out.mkdir(exist_ok=True)
    done = 0
    for name in names:
        dst = out/(pathlib.Path(name).stem+'.npz')
        if dst.exists():
            done += 1; continue
        cap = cv2.VideoCapture(str(ROOT/'crema-d/VideoFlash'/name))
        bs, names_bs, idx = [], None, 0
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
            names_bs = [c.category_name for c in r.face_blendshapes[0]]
        cap.release()
        if bs:
            B = np.array(bs)
            np.savez_compressed(dst, names=names_bs, mean=B.mean(0), peak=B.max(0), frames=len(B))
        done += 1
    return done

if __name__ == '__main__':
    from multiprocessing import Pool
    print('clips', len(clips), flush=True)
    with Pool(4) as pool:
        print('mp', pool.map(mp_work, [clips[i::4] for i in range(4)]), flush=True)
    w = json.load(open(REPO/'app/src/main/assets/emotion_classifier.json'))
    labels, feat = w['labels'], w['featureNames']
    mean, scale = np.array(w['mean']), np.array(w['scale'])
    coef, intercept = np.array(w['coef']), np.array(w['intercept'])
    rows, missing = [], 0
    for name in clips:
        dst = ROOT/'mp_cremad_shipped_val'/(pathlib.Path(name).stem+'.npz')
        if not dst.exists():
            missing += 1; continue
        z = np.load(dst, allow_pickle=True)
        names = list(z['names'])
        m = dict(zip(names, z['mean'])); p = dict(zip(names, z['peak']))
        x = np.array([m.get(f, 0.0) for f in feat] + [p.get(f, m.get(f, 0.0)) for f in feat])
        xs = (x - mean) / np.maximum(scale, 1e-9)
        logits = intercept + coef @ xs
        pred = labels[int(np.argmax(logits))]
        rows.append({'file': name, 'actor': int(name.split('_')[0]),
                     'true': EMO[name.split('_')[2]], 'pred': pred})
    n = len(rows); correct = sum(r['true'] == r['pred'] for r in rows)
    per = {}
    for lab in labels:
        tot = sum(r['true'] == lab for r in rows)
        cor = sum(r['true'] == lab and r['pred'] == lab for r in rows)
        per[lab] = {'correct': cor, 'total': tot, 'recall': round(cor/tot, 4) if tot else None}
    per_actor = {}
    for a in ACTORS:
        sub = [r for r in rows if r['actor'] == a]
        per_actor[str(a)] = {'n': len(sub),
            'acc': round(sum(r['true']==r['pred'] for r in sub)/len(sub), 4) if sub else None}
    result = {'actors': ACTORS, 'clips_total': len(clips), 'clips_scored': n,
              'clips_no_face': missing, 'face_acc': round(correct/n, 4),
              'correct': correct, 'per_class': per, 'per_actor': per_actor,
              'research_best_val_fused': 0.691,
              'diff_pt_vs_research': round((correct/n - 0.691)*100, 1)}
    json.dump(result, open(ROOT/'shipped_weights_results.json', 'w'), indent=2)
    print(json.dumps(result, indent=2))
