#!/usr/bin/env python3
"""Phase 2: complete CREMA-D LFS objects (VideoFlash + AudioWAV only).

pop-os has no git-lfs; this fetches each remaining LFS pointer object
from media.githubusercontent.com (same route as download_cremad_v2.py)
and verifies size AND sha256 against the pointer before replacing it.
AudioMP3 is intentionally skipped (not used by the harness).
Resumable: real files are skipped, pointers are retried. Local only;
raw CREMA-D data is never committed.
"""
import concurrent.futures
import hashlib
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
BASE = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master"


def pointer(p):
    head = p.read_bytes()[:512]
    if not head.startswith(b"version https://git-lfs"):
        return None
    oid = size = None
    for line in head.decode(errors="ignore").splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split()[1])
    return oid, size


def jobs():
    out = []
    for sub, ext in [("VideoFlash", "flv"), ("AudioWAV", "wav")]:
        for p in sorted((ROOT / "crema-d" / sub).glob(f"*.{ext}")):
            ptr = pointer(p)
            if ptr:
                out.append((p, ptr[0], ptr[1], f"{BASE}/{sub}/{p.name}"))
    return out


def download(job):
    p, oid, size, url = job
    tmp = pathlib.Path(str(p) + ".tmp")
    for attempt in range(3):
        try:
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "-o", str(tmp), url],
                check=True, timeout=300)
            data = tmp.read_bytes()
            if len(data) == size and hashlib.sha256(data).hexdigest() == oid:
                tmp.replace(p)
                return p.name, size, None
            err = f"verify failed size={len(data)} want={size}"
        except Exception as e:  # noqa: BLE001 - recorded, retried, reported
            err = repr(e)
        time.sleep(2 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    return p.name, 0, err


def main():
    todo = jobs()
    total = sum(j[2] for j in todo)
    print(f"to download {len(todo)} objects {total} bytes", flush=True)
    t0 = time.time()
    done = got = 0
    failures = []
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        for name, size, err in ex.map(download, todo):
            done += 1
            got += size
            if err:
                failures.append((name, err))
                print("FAIL", name, err, flush=True)
            if done % 500 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} {got/1e6:.0f}MB "
                      f"{time.time()-t0:.0f}s", flush=True)
    print(f"DONE ok={done-len(failures)} fail={len(failures)} "
          f"bytes={got} wall={time.time()-t0:.0f}s", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
