#!/usr/bin/env python3
"""Leave-one-actor-out evaluation: current rule weights vs calibrated.

Conditions:
  A. Current RuleBasedEmotionEstimator weights, raw clip-mean features.
  B. Same weights, per-actor neutral-baseline-subtracted features
     (baseline from that actor's NEUTRAL+CALM clips, simulating
     runtime calibration).
  C. Logistic regression on calibrated features, trained on the other
     actors only (LOAO), coefficients reported for weight rewrite.

Labels are dataset human labels. CALM counts as NEUTRAL (estimator has
no CALM class).
"""
import argparse
import collections
import json
import math
import statistics

from sklearn.linear_model import LogisticRegression

FEATURES = [
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "eyeWideLeft", "eyeWideRight", "noseSneerLeft",
    "noseSneerRight", "jawOpen", "mouthPressLeft", "mouthPressRight",
    "cheekSquintLeft", "cheekSquintRight", "mouthStretchLeft",
    "mouthStretchRight", "eyeSquintLeft", "eyeSquintRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthDimpleLeft", "mouthDimpleRight",
]


def rule_estimate(b):
    s = lambda n: b.get(n, 0.0)
    pair = lambda l, r: (s(l) + s(r)) / 2
    smile = pair("mouthSmileLeft", "mouthSmileRight")
    frown = pair("mouthFrownLeft", "mouthFrownRight")
    brow_down = pair("browDownLeft", "browDownRight")
    brow_inner = s("browInnerUp")
    brow_outer = pair("browOuterUpLeft", "browOuterUpRight")
    eye_wide = pair("eyeWideLeft", "eyeWideRight")
    sneer = pair("noseSneerLeft", "noseSneerRight")
    jaw = s("jawOpen")
    press = pair("mouthPressLeft", "mouthPressRight")
    cheek = pair("cheekSquintLeft", "cheekSquintRight")
    raw = {
        "HAPPY": 2.2 * smile + 0.8 * cheek - 0.6 * brow_down,
        "SAD": 1.8 * frown + 1.4 * brow_inner - 0.8 * smile,
        "ANGRY": 2.0 * brow_down + 1.2 * press + 0.6 * sneer,
        "FEAR": 1.6 * eye_wide + 1.2 * brow_inner + 0.8 * jaw,
        "SURPRISE": 1.6 * brow_outer + 1.2 * jaw + 0.8 * eye_wide,
        "DISGUST": 2.2 * sneer + 0.8 * brow_down,
    }
    raw["NEUTRAL"] = 1.1 - max(raw.values())
    return max(raw, key=raw.get)


def expected(clip):
    return "NEUTRAL" if clip["emotion"] == "CALM" else clip["emotion"]


def baselines(clips):
    by_actor = collections.defaultdict(list)
    for c in clips:
        if c["emotion"] in ("NEUTRAL", "CALM"):
            by_actor[c["actor"]].append(c["mean"])
    return {
        actor: {f: statistics.fmean(m.get(f, 0.0) for m in means)
                for f in FEATURES}
        for actor, means in by_actor.items()
    }


def calibrated(clip, base):
    return {f: max(0.0, clip["mean"].get(f, 0.0) - base.get(f, 0.0))
            for f in FEATURES}


def report(name, pairs):
    total = len(pairs)
    correct = sum(1 for e, p in pairs if e == p)
    per = collections.defaultdict(lambda: [0, 0])
    for e, p in pairs:
        per[e][1] += 1
        per[e][0] += e == p
    print(f"\n{name}: {correct}/{total} = {correct / total:.1%}")
    for k in sorted(per):
        print(f"  {k:9} {per[k][0]}/{per[k][1]}")
    conf = collections.Counter((e, p) for e, p in pairs if e != p)
    print("  top confusions:", conf.most_common(5))
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="fixtures/ravdess_blendshapes.json")
    args = ap.parse_args()
    clips = json.load(open(args.fixture))["clips"]
    actors = sorted({c["actor"] for c in clips})
    print(f"{len(clips)} clips, actors {actors}")
    base = baselines(clips)

    report("A current weights, raw",
           [(expected(c), rule_estimate(c["mean"])) for c in clips])
    report("B current weights, baseline-calibrated",
           [(expected(c), rule_estimate(calibrated(c, base[c["actor"]])))
            for c in clips])

    pairs = []
    coefs = []
    for held in actors:
        train = [c for c in clips if c["actor"] != held]
        test = [c for c in clips if c["actor"] == held]
        X = [[calibrated(c, base[c["actor"]])[f] for f in FEATURES]
             for c in train]
        y = [expected(c) for c in train]
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X, y)
        Xt = [[calibrated(c, base[c["actor"]])[f] for f in FEATURES]
              for c in test]
        pairs += list(zip([expected(c) for c in test], clf.predict(Xt)))
        coefs.append((held, clf))
    report("C logistic regression, calibrated, LOAO", pairs)

    # Full-data coefficients for the weight rewrite (rounded).
    X = [[calibrated(c, base[c["actor"]])[f] for f in FEATURES] for c in clips]
    y = [expected(c) for c in clips]
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    print("\nFull-data coefficients (for weight table):")
    for label, row, intercept in zip(clf.classes_, clf.coef_, clf.intercept_):
        top = sorted(zip(FEATURES, row), key=lambda t: -abs(t[1]))[:6]
        print(f"  {label:9} intercept {intercept:+.2f} " +
              " ".join(f"{f}={v:+.1f}" for f, v in top))


if __name__ == "__main__":
    main()
