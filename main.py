"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the 30 days after a snapshot.

Method (fitted on the 12 public practice snapshots): a logistic model over
per-game features (recent level, shrunken growth slopes, age, favorites
share, session length, distance to the 100k bar, spike penalty, launch
velocity) plus week-level context. The week kind is read off the drift of
established games' daily visits: a flat/declining platform means a week
where nothing breaks out, so the answer is the empty list; a rising
platform means more picks. Two runs are byte-identical: no randomness,
ties broken by game id.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 practice snapshots (2325 eligible games,
# 68 breakouts), L2=3. Feature order:
# [log(L3+1), sl7, sl14, log(age), fav, sess/20, log(visits+1)/10,
#  log(spike+1), nz/14, launch, drift, req,
#  sl7*dc, log(age)*dc, launch*dc, req*dc]  where dc = drift - 1.15.
W = [0.512773605947, 0.047226937665, 0.794759961947, -0.232611412361,
     0.394903958295, 0.204960673491, 0.0610551528632, -0.886748557563,
     0.152699411762, 0.189871428818, 0.233010317345, -0.46642388333,
     0.0468221917425, -0.188805967696, 0.304020084864, -0.012436261436]
B = -4.83248785035
XM = [4.69926375225, 0.0115403371958, 0.0126812040662, 3.57277463403,
      0.052467210006, 0.694935483871, 0.806029058783, 1.06336111535,
      0.852258064516, 1.64824328414, 1.1614867446, 3.37726731623,
      0.00403695622083, 0.0429267778851, 0.0146718584038, 0.0467475291633]
XS = [1.53114402359, 0.0851542000867, 0.0630421583378, 1.5817431165,
      0.0298469759266, 0.38740678636, 0.131499021988, 0.531874291237,
      0.28769713915, 1.20781333336, 0.246677965842, 1.60490541681,
      0.0219305796443, 0.95314967878, 0.504106497008, 0.931471452754]

P_MIN = 0.12


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def slope_of(vals):
    """Log-linear daily growth slope over the nonzero days of vals.

    Returns (slope, n_nonzero). Slopes are clipped; fewer than two
    nonzero days give 0. A slope from two points is mostly noise, so the
    caller shrinks it by the amount of data behind it.
    """
    xs = []
    ys = []
    for i, v in enumerate(vals):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 2:
        return 0.0, len(xs)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, len(xs)
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return max(-0.3, min(0.6, sl)), len(xs)


def platform_drift(games):
    """Last-3-days over first-3-days total visits of established games.

    Established = older than 60 days or already at 25k visits. Their drift
    is the week kind showing in the data: under ~0.98 nothing breaks out,
    ~1.05-1.12 is quiet, ~1.15-1.25 normal, above ~1.3 viral.
    """
    tot = None
    for g in games:
        if g["days_since_release"] > 60 or g["visits"] >= 25000:
            dv = g["daily_visits"]
            if tot is None:
                tot = [0] * len(dv)
            if len(dv) > len(tot):
                tot.extend([0] * (len(dv) - len(tot)))
            for i, v in enumerate(dv):
                tot[i] += v
    if tot is None or sum(tot[:3]) <= 0:
        return 1.0
    return (sum(tot[-3:]) / 3.0) / (sum(tot[:3]) / 3.0 + 1.0)


def game_features(g, drift):
    dv = g["daily_visits"]
    nz = [v for v in dv if v > 0]
    level7 = median(nz[-7:]) if nz else 0.0
    level3 = median(nz[-3:]) if nz else 0.0
    sl7, n7 = slope_of(dv[-7:])
    sl14, n14 = slope_of(dv)
    # Shrink slopes: a slope from 2 points is mostly day-to-day noise.
    sl7 *= n7 / (n7 + 4.0)
    sl14 *= n14 / (n14 + 4.0)
    fav = g["favorites"] / g["visits"] if g["visits"] else 0.0
    age = g["days_since_release"]
    spike = (max(dv) / (level7 + 1.0)) if dv else 0.0
    need = (100000 - g["visits"]) / 30.0
    launch = math.log(level3 + 1.0) - math.log(min(age, 14))
    launch *= len(nz) / (len(nz) + 3.0)
    return {
        "id": g["id"],
        "visits": g["visits"],
        "fav": fav,
        "sess": g.get("avg_session_min", 10),
        "age": age,
        "level3": level3,
        "sl7": sl7,
        "sl14": sl14,
        "drift": drift,
        "need": need,
        "nz": len(nz),
        "spike": spike,
        "launch": launch,
        "req": math.log(need / max(level3, 1.0)),
    }


def breakout_probability(f):
    dc = f["drift"] - 1.15
    x = [
        math.log(f["level3"] + 1.0),
        f["sl7"],
        f["sl14"],
        math.log(f["age"]),
        f["fav"],
        f["sess"] / 20.0,
        math.log(f["visits"] + 1.0) / 10.0,
        math.log(f["spike"] + 1.0),
        f["nz"] / 14.0,
        f["launch"],
        f["drift"],
        f["req"],
        f["sl7"] * dc,
        math.log(f["age"]) * dc,
        f["launch"] * dc,
        f["req"] * dc,
    ]
    z = B
    for wi, xi, mi, si in zip(W, x, XM, XS):
        z += wi * (xi - mi) / si
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def pick_count(drift):
    if drift < 0.98:
        return 0
    if drift < 1.30:
        return 5
    return 10


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    eligible = [game_features(g, drift) for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    scored = sorted(
        ((f["id"], breakout_probability(f)) for f in eligible),
        key=lambda t: (-t[1], t[0]),
    )
    k = pick_count(drift)
    if k <= 0:
        return []
    if len(eligible) == 1:
        return [scored[0][0]]
    return [gid for gid, p in scored[:k] if p >= P_MIN]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def main(argv):
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    pairs = []
    if len(argv) > 1:
        # Local testing: main.py <input.in> [output.out]
        in_path = argv[1]
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = argv[2] if len(argv) > 2 else os.path.join(output_dir, stem + ".out")
        pairs.append((in_path, out_path))
    else:
        for name in sorted(os.listdir(input_dir)):
            if name.endswith(".in"):
                stem = name[:-3]
                pairs.append((
                    os.path.join(input_dir, name),
                    os.path.join(output_dir, stem + ".out"),
                ))
    os.makedirs(output_dir, exist_ok=True)
    for in_path, out_path in pairs:
        process_file(in_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
