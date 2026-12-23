"""Download CREMA-D actors 1011-1020 LFS objects via media URLs,
verify size against LFS pointer. Validation v2 untouched actors."""
import pathlib, subprocess, concurrent.futures
ROOT=pathlib.Path('/home/hatch/workspace/mimic-harness')
BASE="https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master"
jobs=[]
for sub,ext in [('VideoFlash','flv'),('AudioWAV','wav')]:
    for p in sorted((ROOT/'crema-d'/sub).glob(f'*.{ext}')):
        if 1011 <= int(p.name.split('_')[0]) <= 1020:
            txt=p.read_text(errors='ignore')
            size=int([l for l in txt.splitlines() if l.startswith('size ')][0].split()[1]) if txt.startswith('version https://git-lfs') else p.stat().st_size
            if p.stat().st_size!=size: jobs.append((p,size,f"{BASE}/{sub}/{p.name}"))
print('to download',len(jobs),flush=True)
def dl(job):
    p,size,url=job
    subprocess.run(['curl','-sL','-o',str(p)+'.tmp',url],check=True)
    assert pathlib.Path(str(p)+'.tmp').stat().st_size==size,(p,size)
    pathlib.Path(str(p)+'.tmp').replace(p)
    return p.name
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    for i,_ in enumerate(ex.map(dl,jobs)):
        if i%200==0: print(i,flush=True)
print('done',len(jobs))
