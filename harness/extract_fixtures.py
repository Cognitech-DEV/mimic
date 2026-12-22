#!/usr/bin/env python3
"""Extract per-clip blendshape fixtures from RAVDESS AV speech clips.

Filename label: MM-VC-EE-II-SS-RR-AA.mp4
  MM modality (01=full AV), VC vocal channel (01=speech),
  EE emotion (01 neutral, 02 calm, 03 happy, 04 sad, 05 angry,
  06 fearful, 07 disgust, 08 surprised), II intensity, AA actor.

Output fixture JSON is derived data: keep local, do not commit.
"""
import argparse
import json
import pathlib
import statistics
import zipfile

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

EMOTIONS = {
    "01": "NEUTRAL", "02": "CALM", "03": "HAPPY", "04": "SAD",
    "05": "ANGRY", "06": "FEAR", "07": "DISGUST", "08": "SURPRISE",
}
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/1/face_landmarker.task")


def ensure_model(path: pathlib.Path) -> pathlib.Path:
    if not path.exists():
        import urllib.request
        print("downloading face_landmarker.task")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def extract_clip(landmarker, video_path: pathlib.Path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % 2:  # every 2nd frame is enough for clip aggregates
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        if result.face_blendshapes:
            frames.append({c.category_name: c.score
                           for c in result.face_blendshapes[0]})
    cap.release()
    return frames


def aggregate(frames):
    if not frames:
        return None
    names = frames[0].keys()
    return {
        "mean": {n: round(statistics.fmean(f.get(n, 0.0) for f in frames), 4)
                 for n in names},
        "peak": {n: round(max(f.get(n, 0.0) for f in frames), 4)
                 for n in names},
        "framesWithFace": len(frames),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="fixtures/ravdess_blendshapes.json")
    args = ap.parse_args()
    data = pathlib.Path(args.data)
    model = ensure_model(data / "face_landmarker.task")
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        num_faces=1,
    )
    clips = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for zpath in sorted(data.glob("Video_Speech_Actor_*.zip")):
            with zipfile.ZipFile(zpath) as zf:
                names = [n for n in zf.namelist()
                         if n.endswith(".mp4") and n.split("/")[-1].startswith("01-01-")]
                print(zpath.name, len(names), "AV speech clips")
                extract_dir = data / "clips"
                for name in names:
                    dest = extract_dir / pathlib.Path(name).name
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(zf.read(name))
                    parts = dest.stem.split("-")
                    agg = aggregate(extract_clip(landmarker, dest))
                    if agg is None:
                        print("no face", dest.name)
                        continue
                    clips.append({
                        "file": dest.name,
                        "emotion": EMOTIONS[parts[2]],
                        "intensity": int(parts[3]),
                        "actor": int(parts[6]),
                        **agg,
                    })
                    print(dest.name, EMOTIONS[parts[2]], agg["framesWithFace"])
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": "RAVDESS CC BY-NC-SA 4.0, local only",
                                "clips": clips}, indent=1))
    print("wrote", out, len(clips), "clips")


if __name__ == "__main__":
    main()
