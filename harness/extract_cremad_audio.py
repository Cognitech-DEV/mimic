"""CREMA-D audio features, identical feature fn to voice_rescue.py."""
import json, pathlib
import numpy as np, librosa
ROOT=pathlib.Path('/home/hatch/workspace/mimic-harness')
clips=json.load(open(ROOT/'fixtures/cremad_blendshapes.json'))['clips']
def features(wav):
    y,sr=librosa.load(str(wav),sr=16000)
    yt,_=librosa.effects.trim(y,top_db=30)
    if len(yt)<sr//2: yt=y
    f0=librosa.yin(yt,fmin=60,fmax=500,sr=sr)
    rms=librosa.feature.rms(y=yt)[0]
    voiced=rms>np.percentile(rms,40)
    f0v=f0[voiced] if voiced.sum()>5 else f0
    cent=librosa.feature.spectral_centroid(y=yt,sr=sr)[0]
    roll=librosa.feature.spectral_rolloff(y=yt,sr=sr)[0]
    zcr=librosa.feature.zero_crossing_rate(y=yt)[0]
    mfcc=librosa.feature.mfcc(y=yt,sr=sr,n_mfcc=13)
    def stats(a): return [float(np.mean(a)),float(np.std(a)),float(np.percentile(a,90)-np.percentile(a,10))]
    feats=[float(np.log(np.median(f0v)+1)),float(np.std(np.log(f0v+1))),float(np.percentile(f0v,90)/max(np.percentile(f0v,10),1))]
    feats+=stats(np.log(rms+1e-6)); feats+=stats(cent/1000); feats+=stats(roll/1000); feats+=stats(zcr)
    feats+=[float(np.mean(m)) for m in mfcc[1:]]+[float(np.std(m)) for m in mfcc[1:5]]
    feats+=[len(yt)/sr,float(voiced.mean())]
    return feats
rows=[]
for c in clips:
    wav=ROOT/'crema-d/AudioWAV'/(pathlib.Path(c['file']).stem+'.wav')
    rows.append({'file':c['file'],'emotion':c['emotion'],'actor':int(c['actor']),'x':features(wav)})
    if len(rows)%100==0: print(len(rows),flush=True)
json.dump(rows,open(ROOT/'fixtures/cremad_audio.json','w'))
print('extracted',len(rows))
