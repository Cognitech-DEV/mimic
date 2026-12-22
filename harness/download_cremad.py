#!/usr/bin/env python3
"""Download CREMA-D (held-out validation corpus) via git-lfs.

CREMA-D (Cao et al. 2014): 7,442 audio-visual clips, 91 actors,
6 emotions. License: Open Database License (ODbL 1.0) for the
database, Database Contents License (DbCL 1.0) for individual clips;
commercial use and redistribution allowed with attribution. A
publicly used derived database must remain ODbL.

Only AudioWAV and VideoFlash are pulled (~7 GB); AudioMP3 is skipped.
Requires git-lfs on PATH. Data lands in data/crema-d (gitignored).
"""
import argparse
import pathlib
import subprocess
import sys

REPO = "https://github.com/CheyneyComputerScience/CREMA-D.git"


def run(cmd, cwd=None):
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/crema-d")
    args = ap.parse_args()
    dest = pathlib.Path(args.dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", REPO, str(dest)],
            )
    # fetch + checkout instead of lfs pull: no hooks/filter install
    # needed, works in restricted environments.
    run(["git", "lfs", "fetch", "--include=AudioWAV/**,VideoFlash/**"],
        cwd=dest)
    run(["git", "lfs", "checkout", "AudioWAV/**", "VideoFlash/**"],
        cwd=dest)
    wav = len(list((dest / "AudioWAV").glob("*.wav")))
    flv = len(list((dest / "VideoFlash").glob("*.flv")))
    print(f"AudioWAV {wav} files, VideoFlash {flv} files")
    if wav < 7442 or flv < 7442:
        sys.exit("incomplete download; rerun to resume")


if __name__ == "__main__":
    main()
