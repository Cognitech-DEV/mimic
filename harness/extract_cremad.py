#!/usr/bin/env python3
"""Extract per-clip blendshape fixtures from CREMA-D VideoFlash clips.

Filename label: ACTOR_SENTENCE_EMOTION_LEVEL.flv
  EMOTION in ANG/DIS/FEA/HAP/NEU/SAD, LEVEL in LO/MD/HI/XX.
Crowd votes are joined from processedResults/summaryTable.csv
(voice / face / multimodal vote + agreement level).

Same aggregation as extract_fixtures.py (RAVDESS): MediaPipe Face
Landmarker every 2nd frame, clip mean/peak blendshapes. Feature
parity between development and validation corpora is the point.

CREMA-D is ODbL/DbCL: derived fixtures may be redistributed with
attribution, but bulk fixtures stay in the gitignored fixtures/
folder by default. Extraction is resumable: existing output clips
are skipped.
"""
import argparse
import csv
import json
import pathlib
import statistics
from multiprocessing import Pool

EMOTIONS = {
    "ANG": "ANGRY", "DIS": "DISGUST", "FEA": "FEAR",
    "HAP": "HAPPY", "NEU": "NEUTRAL", "SAD": "SAD",
}
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/1/face_landmarker.task")

_landmarker = None


def _init(model_path: str) -> None:
    global _landmarker
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        output_face_blendshapes=True,
        num_faces=1,
    )
    _landmarker = vision.FaceLandmarker.create_from_options(options)


def _extract(video_path: str):
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % 2:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = _landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if result.face_blendshapes:
            frames.append({c.category_name: c.score
                           for c in result.face_blendshapes[0]})
    cap.release()
    if not frames:
        return pathlib.Path(video_path).name, None
    names = frames[0].keys()
    return pathlib.Path(video_path).name, {
        "mean": {n: round(statistics.fmean(f.get(n, 0.0) for f in frames), 4)
                 for n in names},
        "peak": {n: round(max(f.get(n, 0.0) for f in frames), 4)
                 for n in names},
        "framesWithFace": len(frames),
    }


def _level(value: str) -> float:
    # Tied votes are recorded as "30.67:51.00"; take the first share.
    try:
        return float((value or "0").split(":")[0])
    except ValueError:
        return 0.0


def load_votes(root: pathlib.Path) -> dict:
    votes = {}
    with open(root / "processedResults" / "summaryTable.csv") as fh:
        for row in csv.DictReader(fh):
            votes[row["FileName"]] = {
                "voiceVote": row["VoiceVote"],
                "voiceLevel": _level(row["VoiceLevel"]),
                "faceVote": row["FaceVote"],
                "faceLevel": _level(row["FaceLevel"]),
                "multiModalVote": row["MultiModalVote"],
                "multiModalLevel": _level(row["MultiModalLevel"]),
            }
    return votes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/crema-d")
    ap.add_argument("--model", default="data/face_landmarker.task")
    ap.add_argument("--out", default="fixtures/cremad_blendshapes.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--actors", default="",
                    help="comma-separated actor IDs to extract (subset download)")
    ap.add_argument("--limit", type=int, default=0,
                    help="extract at most N new clips (smoke test)")
    args = ap.parse_args()
    root, out = pathlib.Path(args.root), pathlib.Path(args.out)
    model = pathlib.Path(args.model)
    if not model.exists():
        import urllib.request
        model.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model)

    votes = load_votes(root)
    clips = {}
    if out.exists():
        clips = {c["file"]: c for c in json.load(open(out))["clips"]}
    actors = {a.strip() for a in args.actors.split(",") if a.strip()}
    todo = [str(p) for p in sorted((root / "VideoFlash").glob("*.flv"))
            if p.name not in clips
            and (not actors or p.name.split("_")[0] in actors)]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(clips)} cached, {len(todo)} to extract")

    done = 0
    with Pool(args.workers, initializer=_init, initargs=(str(model),)) as pool:
        for name, agg in pool.imap_unordered(_extract, todo, chunksize=8):
            done += 1
            if agg is None:
                print(f"no face: {name}")
                continue
            actor, _sentence, emotion, level = name[:-4].split("_")
            clips[name] = {
                "file": name, "emotion": EMOTIONS[emotion],
                "intensity": level, "actor": int(actor),
                **agg, "votes": votes.get(name[:-4], {}),
            }
            if done % 200 == 0:
                print(f"{done}/{len(todo)}")
                _save(out, clips)
    _save(out, clips)
    print(f"saved {len(clips)} clips to {out}")


def _save(out: pathlib.Path, clips: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "CREMA-D (Cao et al. 2014), ODbL 1.0 / DbCL 1.0, "
                  "https://github.com/CheyneyComputerScience/CREMA-D",
        "clips": [clips[k] for k in sorted(clips)],
    }
    out.write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
