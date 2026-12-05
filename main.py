#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON: ``snapshot_date`` plus a ``games`` list) and
writes the ranked shortlist of eligible games -- those under 25,000 total
visits -- most likely to pass 100,000 visits within the following 30 days.

Method: a 16-feature logistic score fitted on the 12 public practice
snapshots. Each game's features come from its recent level (the median of
its last few nonzero days, so one spike cannot carry a flat game), its
growth slopes over 7 and 14 days (shrunk toward zero when little history
backs them), staying-power signals (favorites share, session length), how
far it still has to go, and the week's platform drift measured on
established games. The drift also sets how many names to return: a flat
week gets none, a normal week five, a viral week ten.

Runs with no arguments (every ``*.in`` under /input becomes the matching
``*.out`` under /output; both directories overridable with the
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables), or with two
arguments naming one input file and one output file. Standard library
only; the same snapshot always yields the same bytes.
"""

import json
import math
import os
import statistics
import sys

# --- fitted logistic model (L2 = 3.0, fit on the 12 practice weeks) ---
# Feature order: log recent level, 7-day slope, 14-day slope, log age,
# favorites share, session length / 20, log visits / 10, log spike,
# nonzero-day share, launch velocity, platform drift, log required rate,
# then the 7-day slope, log age, launch velocity and required rate each
# interacted with (drift - 1.15).
WEIGHTS = [
    0.5127736059, 0.0472269377, 0.7947599619, -0.2326114124,
    0.3949039583, 0.2049606735, 0.0610551529, -0.8867485576,
    0.1526994118, 0.1898714288, 0.2330103173, -0.4664238833,
    0.0468221917, -0.1888059677, 0.3040200849, -0.0124362614,
]
CENTER = [
    4.6992637523, 0.0115403372, 0.0126812041, 3.572774634,
    0.05246721, 0.6949354839, 0.8060290588, 1.0633611153,
    0.8522580645, 1.6482432841, 1.1614867446, 3.3772673162,
    0.0040369562, 0.0429267779, 0.0146718584, 0.0467475292,
]
SCALE = [
    1.5311440236, 0.0851542001, 0.0630421583, 1.5817431165,
    0.0298469759, 0.3874067864, 0.131499022, 0.5318742912,
    0.2876971391, 1.2078133334, 0.2466779658, 1.6049054168,
    0.0219305796, 0.9531496788, 0.504106497, 0.9314714528,
]
BIAS = -4.8324878504

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
DAYS_TO_BREAKOUT = 30
MIN_PROB = 0.12
DRIFT_QUIET = 0.98
DRIFT_VIRAL = 1.30
DRIFT_CENTER = 1.15


def _median_or_zero(values):
    """Median of a list, or 0.0 when it is empty."""
    return statistics.median(values) if values else 0.0


def _log_slope(days):
    """Log-linear slope of the positive daily counts, clipped to a sane
    band, plus how many positive days backed it.

    A slope from two days of data is mostly day-to-day noise, so callers
    shrink it by the count returned here.
    """
    xs = []
    ys = []
    for i, v in enumerate(days):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    n = len(xs)
    if n < 2:
        return 0.0, n
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return max(-0.3, min(0.6, slope)), n


def _platform_drift(games):
    """Drift of the established games: mean of their last 3 days of daily
    visits over the mean of their first 3 days.

    Established means released more than 60 days ago or already at 25,000
    visits. Falls back to 1.0 (flat) when there is nothing to measure.
    """
    totals = None
    for game in games:
        if game["days_since_release"] > 60 or game["visits"] >= 25000:
            daily = game["daily_visits"]
            if totals is None:
                totals = [0] * len(daily)
            if len(daily) > len(totals):
                totals.extend([0] * (len(daily) - len(totals)))
            for i, v in enumerate(daily):
                totals[i] += v
    if not totals or sum(totals[:3]) <= 0:
        return 1.0
    return (sum(totals[-3:]) / 3.0) / (sum(totals[:3]) / 3.0 + 1.0)


def _features(game, drift):
    """The 16 model features for one eligible game."""
    daily = game["daily_visits"]
    nonzero = [v for v in daily if v > 0]
    recent_level = _median_or_zero(nonzero[-3:])
    week_level = _median_or_zero(nonzero[-7:])
    slope7, n7 = _log_slope(daily[-7:])
    slope14, n14 = _log_slope(daily)
    slope7 = slope7 * n7 / (n7 + 4.0)
    slope14 = slope14 * n14 / (n14 + 4.0)
    age = game["days_since_release"]
    visits = game["visits"]
    fav_share = game["favorites"] / visits if visits else 0.0
    spike = (max(daily) / (week_level + 1.0)) if daily else 0.0
    need = (BREAKOUT_VISITS - visits) / float(DAYS_TO_BREAKOUT)
    launch_raw = math.log(recent_level + 1.0) - math.log(min(age, 14))
    launch = launch_raw * len(nonzero) / (len(nonzero) + 3.0)
    required = math.log(need / max(recent_level, 1.0))
    log_age = math.log(age)
    drift_gap = drift - DRIFT_CENTER
    return [
        math.log(recent_level + 1.0),
        slope7,
        slope14,
        log_age,
        fav_share,
        game.get("avg_session_min", 10) / 20.0,
        math.log(visits + 1.0) / 10.0,
        math.log(spike + 1.0),
        len(nonzero) / 14.0,
        launch,
        drift,
        required,
        slope7 * drift_gap,
        log_age * drift_gap,
        launch * drift_gap,
        required * drift_gap,
    ]


def _probability(features):
    """Logistic score of one game's feature vector."""
    z = BIAS
    for w, c, s, x in zip(WEIGHTS, CENTER, SCALE, features):
        z += w * (x - c) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _pick_count(drift):
    """How many names a week of this drift gets: none when flat, five
    when normal, ten when viral."""
    if drift < DRIFT_QUIET:
        return 0
    if drift < DRIFT_VIRAL:
        return 5
    return 10


def rank_snapshot(snapshot):
    """Ranked shortlist of game ids for one snapshot object."""
    games = snapshot.get("games", [])
    drift = _platform_drift(games)
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        scored.append((game["id"], _probability(_features(game, drift))))
    scored.sort(key=lambda item: -item[1])
    limit = _pick_count(drift)
    if limit == 0 or not scored:
        return []
    if len(scored) == 1:
        return [scored[0][0]]
    return [gid for gid, p in scored[:limit] if p >= MIN_PROB]


def _answer_file(in_path, out_path):
    """Read one snapshot file, write its ranked list to one output file."""
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def _answer_dir(in_dir, out_dir):
    """Answer every ``*.in`` file in a directory, deterministically."""
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        _answer_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, name[:-3] + ".out"),
        )


def main(argv):
    if len(argv) == 1:
        _answer_dir(
            os.environ.get("MAKEFUN_INPUT_DIR", "/input"),
            os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"),
        )
    elif len(argv) == 3:
        _answer_file(argv[1], argv[2])
    else:
        sys.stderr.write("usage: main.py [input.in output.out]\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
