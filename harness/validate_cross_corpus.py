#!/usr/bin/env python3
"""Cross-corpus validation: freeze on RAVDESS, evaluate on CREMA-D.

Protocol (results/DECISIONS.md 2026-12-23): development corpus is
RAVDESS; CREMA-D is held-out validation. Nothing is tuned on CREMA-D
here. Shared label space is the 6 CREMA-D classes; RAVDESS CALM and
SURPRISE clips are excluded from training and from the reference
number so the gap figure is apples-to-apples.

Reported:
  - RAVDESS leave-one-actor-out reference (6-class)
  - CREMA-D all clips
  - CREMA-D subset where the crowd face vote agrees with the intended
    emotion, and the face-agreement >= 70 subset (perceived-label
    cleanliness; intended labels are noisy by design)
Conditions: rule weights and logistic regression, both on
per-actor neutral-baseline-calibrated clip-mean blendshapes
(calibration uses each corpus's own neutral clips, as runtime
calibration would).
"""
import argparse
import collections
import json
import statistics

from sklearn.linear_model import LogisticRegression

from evaluate_loao import FEATURES, calibrated, report, rule_estimate

CLASSES = ["ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD"]
VOTE = {"A": "ANGRY", "D": "DISGUST", "F": "FEAR",
        "H": "HAPPY", "N": "NEUTRAL", "S": "SAD"}


def baselines(clips):
    by_actor = collections.defaultdict(list)
    for c in clips:
        if c["emotion"] == "NEUTRAL":
            by_actor[c["actor"]].append(c["mean"])
    return {
        actor: {f: statistics.fmean(m.get(f, 0.0) for m in means)
                for f in FEATURES}
        for actor, means in by_actor.items()
    }


def features(clips, base):
    return [[calibrated(c, base[c["actor"]])[f] for f in FEATURES]
            for c in clips]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess", default="fixtures/ravdess_blendshapes.json")
    ap.add_argument("--cremad", default="fixtures/cremad_blendshapes.json")
    args = ap.parse_args()

    rav = [c for c in json.load(open(args.ravdess))["clips"]
           if c["emotion"] in CLASSES]
    cre = [c for c in json.load(open(args.cremad))["clips"]
           if c["emotion"] in CLASSES]
    rav_base, cre_base = baselines(rav), baselines(cre)
    cre = [c for c in cre if c["actor"] in cre_base]
    print(f"RAVDESS {len(rav)} clips / {len(rav_base)} actors; "
          f"CREMA-D {len(cre)} clips / {len(cre_base)} actors")

    # Reference: RAVDESS LOAO, same features/classes.
    pairs = []
    for held in sorted(rav_base):
        train = [c for c in rav if c["actor"] != held]
        test = [c for c in rav if c["actor"] == held]
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(
            features(train, rav_base), [c["emotion"] for c in train])
        pairs += list(zip([c["emotion"] for c in test],
                          clf.predict(features(test, rav_base))))
    report("RAVDESS LOAO logreg (reference)", pairs)

    # Frozen model: all RAVDESS, evaluated on CREMA-D untouched.
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(
        features(rav, rav_base), [c["emotion"] for c in rav])
    subsets = {
        "all": cre,
        "face vote agrees": [
            c for c in cre
            if VOTE.get(c["votes"].get("faceVote")) == c["emotion"]],
        "face agreement >=70": [
            c for c in cre if c["votes"].get("faceLevel", 0) >= 70],
    }
    for name, subset in subsets.items():
        if not subset:
            continue
        report(f"CREMA-D {name} logreg (frozen)",
               list(zip([c["emotion"] for c in subset],
                        clf.predict(features(subset, cre_base)))))
        report(f"CREMA-D {name} rule weights",
               [(c["emotion"],
                 rule_estimate(calibrated(c, cre_base[c["actor"]])))
                for c in subset])


if __name__ == "__main__":
    main()
