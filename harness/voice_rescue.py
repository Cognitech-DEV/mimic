import collections, json, pathlib, subprocess, tempfile, statistics
import numpy as np, librosa
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

CLIPS = pathlib.Path('/home/hatch/workspace/mimic-harness/data/clips')
EMO = {"01":"NEUTRAL","02":"CALM","03":"HAPPY","04":"SAD","05":"ANGRY","06":"FEAR","07":"DISGUST","08":"SURPRISE"}

def features(mp4):
    with tempfile.NamedTemporaryFile(suffix='.wav') as tf:
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(mp4),'-ac','1','-ar','16000',tf.name],check=True)
        y,sr = librosa.load(tf.name, sr=16000)
    # trim silence
    yt,_ = librosa.effects.trim(y, top_db=30)
    if len(yt) < sr//2: yt = y
    f0 = librosa.yin(yt, fmin=60, fmax=500, sr=sr)
    rms = librosa.feature.rms(y=yt)[0]
    voiced = rms > np.percentile(rms, 40)
    f0v = f0[voiced] if voiced.sum()>5 else f0
    cent = librosa.feature.spectral_centroid(y=yt, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(y=yt, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y=yt)[0]
    mfcc = librosa.feature.mfcc(y=yt, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_cqt(y=yt, sr=sr)
    def stats(a): return [float(np.mean(a)), float(np.std(a)), float(np.percentile(a,90)-np.percentile(a,10))]
    feats = []
    feats += [float(np.log(np.median(f0v)+1)), float(np.std(np.log(f0v+1))), float(np.percentile(f0v,90)/max(np.percentile(f0v,10),1))]
    feats += stats(np.log(rms+1e-6))
    feats += stats(cent/1000); feats += stats(roll/1000); feats += stats(zcr)
    feats += [float(np.mean(m)) for m in mfcc[1:]] + [float(np.std(m)) for m in mfcc[1:5]]
    feats += [len(yt)/sr, float(voiced.mean())]
    return feats

rows=[]
for mp4 in sorted(CLIPS.glob('01-01-*.mp4')):
    p = mp4.stem.split('-')
    rows.append({'file':mp4.name,'emotion':EMO[p[2]],'actor':int(p[6]),'x':features(mp4)})
    if len(rows)%80==0: print(len(rows), flush=True)
json.dump(rows, open('/home/hatch/workspace/mimic-harness/fixtures/ravdess_audio.json','w'))
print('extracted', len(rows))

def expected(r): return 'NEUTRAL' if r['emotion']=='CALM' else r['emotion']
# per-actor baseline normalization on F0/energy dims (0,3) using NEUTRAL+CALM
base={}
for a in sorted({r['actor'] for r in rows}):
    sel=[r['x'] for r in rows if r['actor']==a and r['emotion'] in ('NEUTRAL','CALM')]
    base[a]=np.mean(sel,axis=0)
for r in rows:
    x=np.array(r['x'],dtype=float); b=base[r['actor']]
    x[0]-=b[0]; x[3]-=b[3]  # log F0 level, log energy level relative to own neutral
    r['xn']=x

def loao(get_x, name):
    pairs=[]; probs={}
    for held in sorted({r['actor'] for r in rows}):
        tr=[r for r in rows if r['actor']!=held]; te=[r for r in rows if r['actor']==held]
        clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,C=1.0))
        clf.fit([get_x(r) for r in tr],[expected(r) for r in tr])
        pred=clf.predict([get_x(r) for r in te])
        pairs+=list(zip([expected(r) for r in te],pred))
        for r,p in zip(te, clf.predict_proba([get_x(r) for r in te])):
            probs[r['file']]=(list(clf.classes_), p)
    per=collections.defaultdict(lambda:[0,0])
    for e,p in pairs: per[e][1]+=1; per[e][0]+= e==p
    cor=sum(v[0] for v in per.values()); tot=sum(v[1] for v in per.values())
    print(f"\n{name}: {cor}/{tot} = {cor/tot:.1%}")
    for k in sorted(per): print(f"  {k:9} {per[k][0]}/{per[k][1]}")
    print('  top confusions:', collections.Counter((e,p) for e,p in pairs if e!=p).most_common(5))
    return probs

audio_probs = loao(lambda r: r['xn'], 'Audio only (prosody+MFCC, speaker-normalized), LOAO')
json.dump({k:[v[0],v[1].tolist()] for k,v in audio_probs.items()},
          open('/home/hatch/workspace/mimic-harness/fixtures/audio_loao_probs.json','w'))
