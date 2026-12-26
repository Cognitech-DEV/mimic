#!/usr/bin/env python3
"""Sensory (perceived-quality) metrics for streaming emotion estimates.

Accuracy alone does not describe what a user perceives from a live
estimator: false alarms during neutral periods, label flicker, how
long the estimate takes to settle on the truth, and whether the
reported confidence means anything. This module defines those four
quantities as pure functions over timestamped prediction segments.

Input format
------------
A *segment* is one continuous ground-truth interval (e.g. one clip,
or one annotated span of a live session)::

    {
        "true_label": str,               # constant over the segment
        "t_start": float,                # seconds, segment start
        "t_end": float,                  # seconds, segment end (> t_start)
        "steps": [                       # decisions, time-ordered
            {"t": float,                 # decision time (s)
             "pred_label": str,          # argmax label shown to user
             "probs": {label: float}},   # full distribution (optional
            ...                          #   for non-ECE metrics)
        ],
    }

Assumptions: steps are the user-visible decisions at a fixed stride
(250 ms in the app); ``pred_label`` is what the UI showed (post any
smoothing/gating); segment boundaries are ground truth, so switches
*across* segments are never counted. All functions take a list of
segments and pool durations/counts across them (micro-average), which
weights long segments more; per-segment values are available from the
``*_per_segment`` helpers where censoring matters.

Run ``python sensory_metrics.py`` for the unit self-test.
"""
import math

NEUTRAL = "NEUTRAL"


def _duration(seg):
    return max(0.0, float(seg["t_end"]) - float(seg["t_start"]))


def neutral_false_alarm_rate(segments, neutral_label=NEUTRAL,
                             merge_gap_s=0.5, min_event_steps=1):
    """False-alarm events per minute of true-NEUTRAL time.

    An *event* is a maximal run of consecutive non-neutral predictions
    inside a true-neutral segment. Runs separated by a neutral gap of
    at most ``merge_gap_s`` seconds (gap measured between the last
    false step of one run and the first false step of the next) are
    merged into one event: a 250 ms flicker back to NEUTRAL does not
    make the user perceive two separate alarms. Runs shorter than
    ``min_event_steps`` steps are discarded before merging (default 1
    = keep everything; set 2 to ignore single-stride blips).

    Returns dict with ``events``, ``neutral_minutes`` and
    ``events_per_minute`` (None if no neutral time was observed).
    """
    events, neutral_s = 0, 0.0
    for seg in segments:
        if seg["true_label"] != neutral_label:
            continue
        neutral_s += _duration(seg)
        runs = []  # [first_t, last_t, n_steps]
        for step in seg["steps"]:
            if step["pred_label"] == neutral_label:
                continue
            if runs and step["t"] - runs[-1][1] <= merge_gap_s + _stride(seg):
                runs[-1][1] = step["t"]
                runs[-1][2] += 1
            else:
                runs.append([step["t"], step["t"], 1])
        events += sum(1 for r in runs if r[2] >= min_event_steps)
    minutes = neutral_s / 60.0
    return {"events": events, "neutral_minutes": minutes,
            "events_per_minute": events / minutes if minutes else None}


def _stride(seg):
    ts = [s["t"] for s in seg["steps"]]
    diffs = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return sorted(diffs)[len(diffs) // 2] if diffs else 0.0


def label_switch_rate(segments):
    """User-visible label changes per minute of observed time.

    Counts consecutive steps within a segment whose ``pred_label``
    differs, divided by total segment duration (all true labels).
    The first step of a segment is not a switch (no prior display
    state is assumed). Lower is calmer; 0 means a frozen display.
    """
    switches, total_s = 0, 0.0
    for seg in segments:
        total_s += _duration(seg)
        preds = [s["pred_label"] for s in seg["steps"]]
        switches += sum(1 for a, b in zip(preds, preds[1:]) if a != b)
    minutes = total_s / 60.0
    return {"switches": switches, "minutes": minutes,
            "switches_per_minute": switches / minutes if minutes else None}


def time_to_correct(segments, k=2):
    """Latency from segment start until the prediction is stably right.

    For each segment, the time of the first step that begins a run of
    at least ``k`` consecutive correct predictions, minus ``t_start``.
    ``k=2`` at 250 ms stride means "correct and still correct one
    stride later" (0.5 s of sustained correctness), which ignores
    lucky single-stride hits.

    Censoring: segments that never achieve a k-run are right-censored
    at their duration. They are *not* dropped silently and *not*
    imputed as the duration in the median; instead the result reports
    ``censored_fraction`` alongside the median/mean over reached
    segments and a restricted mean (censored counted at duration,
    i.e. a lower bound on the true mean latency). Comparing two
    systems requires all three numbers: a system can win the median
    by only ever settling on easy segments.
    """
    latencies, censored, durations = [], 0, []
    for seg in segments:
        durations.append(_duration(seg))
        run, hit = 0, None
        for step in seg["steps"]:
            run = run + 1 if step["pred_label"] == seg["true_label"] else 0
            if run >= k:
                hit = step["t"] - (k - 1) * _stride(seg) - seg["t_start"]
                break
        if hit is None:
            censored += 1
        else:
            latencies.append(max(0.0, hit))
    n = len(segments)
    lat = sorted(latencies)
    median = (lat[len(lat) // 2] if len(lat) % 2
              else 0.5 * (lat[len(lat) // 2 - 1] + lat[len(lat) // 2])) \
        if lat else None
    restricted = (sum(latencies) + sum(
        d for d, seg in zip(durations, segments)
        if _ttc_censored(seg, k))) / n if n else None
    return {"n_segments": n, "n_reached": len(latencies),
            "censored_fraction": censored / n if n else None,
            "median_s": median,
            "mean_reached_s": sum(latencies) / len(latencies)
            if latencies else None,
            "restricted_mean_s": restricted, "k": k}


def _ttc_censored(seg, k):
    run = 0
    for step in seg["steps"]:
        run = run + 1 if step["pred_label"] == seg["true_label"] else 0
        if run >= k:
            return False
    return True


def expected_calibration_error(segments, n_bins=10):
    """ECE of the top-label confidence, equal-width bins over [0, 1].

    For each step, confidence = max prob, correct = argmax == truth.
    ECE = sum_b (n_b / N) * |acc_b - mean_conf_b|. Also returns the
    per-bin table (count, mean confidence, accuracy) so a reliability
    diagram can be drawn, plus mean confidence and overall accuracy
    (their gap is the signed over/under-confidence). Steps without
    ``probs`` are skipped and counted in ``n_skipped``.
    """
    bins = [{"n": 0, "conf": 0.0, "correct": 0} for _ in range(n_bins)]
    n, skipped, conf_sum, correct_sum = 0, 0, 0.0, 0
    for seg in segments:
        for step in seg["steps"]:
            probs = step.get("probs")
            if not probs:
                skipped += 1
                continue
            label, conf = max(probs.items(), key=lambda kv: kv[1])
            correct = label == seg["true_label"]
            b = min(n_bins - 1, int(conf * n_bins))
            bins[b]["n"] += 1
            bins[b]["conf"] += conf
            bins[b]["correct"] += correct
            n += 1
            conf_sum += conf
            correct_sum += correct
    ece = 0.0
    table = []
    for i, b in enumerate(bins):
        if b["n"]:
            mean_conf, acc = b["conf"] / b["n"], b["correct"] / b["n"]
            ece += b["n"] / n * abs(acc - mean_conf)
        else:
            mean_conf, acc = None, None
        table.append({"bin_lo": i / n_bins, "bin_hi": (i + 1) / n_bins,
                      "n": b["n"], "mean_confidence": mean_conf,
                      "accuracy": acc})
    return {"ece": ece if n else None, "n_steps": n, "n_skipped": skipped,
            "mean_confidence": conf_sum / n if n else None,
            "accuracy": correct_sum / n if n else None, "bins": table}


def sensory_summary(segments, k=2, merge_gap_s=0.5, n_bins=10):
    """All four sensory metrics in one flat dict (for CSV/report rows)."""
    far = neutral_false_alarm_rate(segments, merge_gap_s=merge_gap_s)
    sw = label_switch_rate(segments)
    ttc = time_to_correct(segments, k=k)
    ece = expected_calibration_error(segments, n_bins=n_bins)
    return {
        "neutral_far_events_per_min": far["events_per_minute"],
        "neutral_far_events": far["events"],
        "neutral_minutes": far["neutral_minutes"],
        "label_switches_per_min": sw["switches_per_minute"],
        "ttc_median_s": ttc["median_s"],
        "ttc_mean_reached_s": ttc["mean_reached_s"],
        "ttc_restricted_mean_s": ttc["restricted_mean_s"],
        "ttc_censored_fraction": ttc["censored_fraction"],
        "ece": ece["ece"],
        "mean_confidence": ece["mean_confidence"],
        "step_accuracy": ece["accuracy"],
    }


def _seg(true, preds, t0=0.0, stride=0.25, conf=0.9):
    steps = []
    for i, p in enumerate(preds):
        probs = {p: conf, true: 1.0 - conf} if p != true else {p: conf}
        steps.append({"t": t0 + (i + 1) * stride, "pred_label": p,
                      "probs": probs})
    return {"true_label": true, "t_start": t0,
            "t_end": t0 + len(preds) * stride, "steps": steps}


def _self_test():
    # NEUTRAL FAR: 60 s neutral, two separated false runs + one blip
    # 0.25 s after a run (merged at merge_gap 0.5).
    neu = _seg("NEUTRAL", ["NEUTRAL"] * 40 + ["FEAR"] * 4
               + ["NEUTRAL"] * 20 + ["SAD"] + ["NEUTRAL"]
               + ["SAD"] + ["NEUTRAL"] * 40 + ["ANGRY"] * 2
               + ["NEUTRAL"] * 131)
    assert abs(neu["t_end"] - 60.0) < 1e-9, neu["t_end"]
    r = neutral_false_alarm_rate([neu])
    assert r["events"] == 3, r  # FEAR run, merged SAD pair, ANGRY run
    assert abs(r["events_per_minute"] - 3.0) < 1e-9, r
    r2 = neutral_false_alarm_rate([neu], merge_gap_s=0.0)
    assert r2["events"] == 4, r2
    assert neutral_false_alarm_rate(
        [_seg("FEAR", ["FEAR"] * 4)])["events_per_minute"] is None

    # Switch rate: 3 switches in 1 s -> 180/min.
    sw = label_switch_rate([_seg("FEAR", ["FEAR", "SAD", "SAD", "FEAR"])])
    assert sw["switches"] == 2 and abs(sw["switches_per_minute"] - 120) < 1e-9

    # TTC k=2: correct run starts at step index 2 (t=0.75); latency
    # is counted from the run's first step.
    ttc = time_to_correct([_seg("HAPPY", ["SAD", "NEUTRAL", "HAPPY",
                                          "HAPPY", "SAD"])], k=2)
    assert ttc["n_reached"] == 1 and abs(ttc["median_s"] - 0.75) < 1e-9, ttc
    # Censoring: one never-correct segment of 1 s.
    ttc2 = time_to_correct([_seg("HAPPY", ["HAPPY", "HAPPY"]),
                            _seg("FEAR", ["SAD"] * 4)], k=2)
    assert ttc2["censored_fraction"] == 0.5, ttc2
    assert abs(ttc2["restricted_mean_s"] - (0.25 + 1.0) / 2) < 1e-9, ttc2

    # ECE: 10 steps at conf 0.9, 9 correct -> |0.9-0.9| = 0.
    segs = [_seg("FEAR", ["FEAR"] * 9 + ["SAD"], conf=0.9)]
    e = expected_calibration_error(segs)
    assert abs(e["ece"]) < 1e-9 and abs(e["accuracy"] - 0.9) < 1e-9, e
    # All wrong at conf 0.9 -> ECE 0.9.
    e2 = expected_calibration_error([_seg("FEAR", ["SAD"] * 4, conf=0.9)])
    assert abs(e2["ece"] - 0.9) < 1e-9, e2

    s = sensory_summary([neu])
    assert s["neutral_far_events"] == 3 and math.isfinite(s["ece"])
    print("sensory_metrics self-test: OK")


if __name__ == "__main__":
    _self_test()
