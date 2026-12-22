#!/usr/bin/env python3
"""Download RAVDESS actor speech AV zips from Zenodo (local use only).

RAVDESS is CC BY-NC-SA 4.0: do not commit or redistribute the data.
"""
import argparse
import pathlib
import urllib.request

BASE = "https://zenodo.org/api/records/1188976/files/{name}/content"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors", default="01,02")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for actor in args.actors.split(","):
        name = f"Video_Speech_Actor_{actor.strip()}.zip"
        dest = out / name
        if dest.exists():
            print("exists", dest)
            continue
        print("downloading", name)
        urllib.request.urlretrieve(BASE.format(name=name), dest)
        print("done", dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
