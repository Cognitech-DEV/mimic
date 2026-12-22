import json, pathlib, subprocess, tempfile, time
import numpy as np, cv2, librosa
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DATA = pathlib.Path('/home/hatch/workspace/mimic-harness/data')
CLIPS = DATA/'clips'
EMO = {"01":"NEUTRAL","02":"CALM","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}
opts = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(DATA/'face_landmarker.task')),
    running_mode=vision.RunningMode.IMAGE, output_face_blendshapes=True, num_faces=1)
landmarker = vision.FaceLandmarker.create_from_options(opts)

out = {}
t_face = 0.0; n_face = 0; t_audio = 0.0
for i, mp4 in enumerate(sorted(CLIPS.glob('01-01-*.mp4'))):
    p = mp4.stem.split('-')
    cap = cv2.VideoCapture(str(mp4)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []; idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        idx += 1
        if idx % 2: continue
        t0=time.time()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        t_face += time.time()-t0; n_face += 1
        if res.face_blendshapes:
            frames.append([c.score for c in res.face_blendshapes[0]])
    cap.release()
    names = [c.category_name for c in res.face_blendshapes[0]] if res.face_blendshapes else []
    with tempfile.NamedTemporaryFile(suffix='.wav') as tf:
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(mp4),'-ac','1','-ar','16000',tf.name],check=True)
        y,sr = librosa.load(tf.name, sr=16000)
    t0=time.time()
    hop=512
    f0 = librosa.yin(y, fmin=60, fmax=500, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
    t_audio += time.time()-t0
    audio = np.vstack([np.log(f0+1), np.log(rms+1e-6), cent/1000, mfcc[1:]]).T
    out[mp4.name] = {'emotion':EMO[p[2]],'actor':int(p[6]),'fps':fps/2,
                     'face':np.array(frames,dtype=np.float32),
                     'audio':audio.astype(np.float32),'audio_hop_s':hop/sr}
    if i%80==0: print(i, flush=True)
np.savez_compressed('/home/hatch/workspace/mimic-harness/fixtures/timeseries.npz',
                    data=np.array([out],dtype=object), names=np.array(names))
print('done', len(out), 'face ms/frame', t_face/max(n_face,1)*1000, 'audio s/clip', t_audio/len(out))
