#!/usr/bin/env python3
"""Undervisited Radar entry.

Reads each /input/<id>.in snapshot and writes /output/<id>.out with
{"ranked": [game ids]}: at most 10 unique eligible games (visits < 25,000)
ranked by estimated breakout probability.

Model: logistic regression over per-game growth/level/quality features plus
snapshot-level platform-drift features, fitted on the kit's 12 practice
snapshots. Selection: empty list on detected no-breakout weeks (platform
drifting down), otherwise the top round(1.2 * sum of probabilities) games.
Stdlib only, deterministic, no network.
"""

import json
import math
import os
import sys

MEANS = [4.750242819366403, 6.543975194096584, 0.2548597019835421, 0.10409666190728424, 0.10901385834712267, 0.02067026927564813, -0.013304140980830152, 0.0470730125422039, 0.5246721000601697, 1.3898709677419354, 1.346318325209426, -3.3256647312619942, 3.5727746340272715, 0.2563440860215054, 0.056344086021505375, 0.32440259795114856, 0.2685391948750722, 0.506452636968766, 0.1816512056504815, -0.006838471593418604, 0.07177639831999513, 0.3780454847086387, 1.5820668835458833, 4.512700446591843, 2.1409021316456984, 0.15456812090807207, 2.686763529275196, 1.0093258218202898, 4.7270918837007585, -0.009360226472340907, 0.09741444220122672]
SDS = [1.560169738894182, 1.539383480049633, 0.846940042235676, 0.948684127470313, 0.5254355779881038, 0.6199548723021252, 1.6555830852918492, 0.5973235101388408, 0.2984697492663668, 0.7748135707201971, 0.6867783882823827, 1.6343336637624986, 1.581743115502804, 0.4366140121243298, 0.23058497347378595, 1.3494340555867832, 0.16940033761977358, 0.2083046069726123, 0.1539037686452086, 0.1292876952694261, 0.14263983285752002, 1.322605816195165, 5.0588142500063595, 1.5083366810210725, 1.3543152905989326, 0.7896241400537528, 0.4383300699613131, 0.2913216435901998, 1.5128291234889701, 0.5998157108421052, 0.5039474024654621]
BIAS = -4.438468002502083
WEIGHTS = [0.18845956013737844, 0.049411438614237295, -0.1517038457473655, -0.18080100116874664, 0.21996546051984653, 0.06223102730516505, -0.08182506718426082, -0.18053326860000252, 0.20246029990178616, -0.01211797687858162, 0.061276202124308024, 0.16577215042067953, -0.20626473964411615, -0.0732094790334242, 0.07240231644871345, 0.12226482591828136, -0.13749303530569462, 0.3662393293627308, 0.14162934954085776, 0.38344031210957163, 0.026331922901364404, -0.15970405462305298, -0.05285123999648918, 0.38809044085638267, 0.21949134283784894, 0.2506762533098257, 0.02027054033120257, 0.12379886410356228, 0.1492191210325323, 0.20423743853127277, 0.3421603746859499]


def num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def daily_of(g):
    dv = g.get("daily_visits")
    if not isinstance(dv, list):
        return []
    return [max(num(x), 0.0) for x in dv]


def series(g):
    d = daily_of(g)
    age = g.get("days_since_release")
    if isinstance(age, (int, float)) and not isinstance(age, bool) and 1 <= int(age) < len(d):
        d = d[-int(age):]
    while len(d) > 1 and d[0] == 0:
        d = d[1:]
    return d


def log_slope(d):
    ys = [math.log(x + 1.0) for x in d]
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (ys[i] - my) for i in range(n)) / den if den else 0.0


def trend_stats(d):
    ys = [math.log(x + 1.0) for x in d]
    n = len(ys)
    if n < 3:
        return 0.0, 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    slope = sum((i - mx) * (ys[i] - my) for i in range(n)) / den if den else 0.0
    resid = [ys[i] - (my + slope * (i - mx)) for i in range(n)]
    sd = math.sqrt(sum(r * r for r in resid) / n) or 1.0
    sxy = sum((i - mx) * (ys[i] - my) for i in range(n))
    syy = sum((y - my) ** 2 for y in ys)
    corr = sxy / math.sqrt(den * syy) if den and syy else 0.0
    return slope, corr, slope / sd


def game_feats(g):
    d = series(g)
    v = num(g.get("visits"))
    n = len(d)
    last3 = sum(d[-3:]) / min(3, n) if n else 0.0
    last7 = sum(d[-7:]) if n else 0.0
    slope_all = log_slope(d)
    slope7 = log_slope(d[-7:]) if n >= 3 else slope_all
    favr = num(g.get("favorites")) / max(v, 1.0)
    sess = num(g.get("avg_session_min"))
    age = num(g.get("days_since_release"), float(n)) or float(n)
    spike = (max(d[-7:]) / last7) if last7 > 0 else 0.0
    if n >= 6:
        acc = (sum(d[-3:]) + 3) / (sum(d[-6:-3]) + 3)
    else:
        acc = 1.0
    return {
        "v": v, "d": d, "n": n, "last3": last3, "last7": last7,
        "slope": slope_all, "slope7": slope7, "favr": favr, "sess": sess,
        "age": age, "spike": spike, "acc": acc, "last": d[-1] if d else 0.0,
    }


def snap_feats(games):
    # Platform drift: slope of total daily visits (series aligned to the end),
    # median slope of established games, and their aggregate week ratio.
    width = 0
    for g in games:
        width = max(width, min(len(daily_of(g)), 14))
    days = [0.0] * width
    for g in games:
        dv = daily_of(g)[-14:]
        off = width - len(dv)
        for i, x in enumerate(dv):
            days[off + i] += x
    tot_slope = log_slope(days) if width >= 2 else 0.0

    def med_slope(gs):
        ss = []
        for g in gs:
            d = daily_of(g)[-14:]
            if len(d) < 7 or sum(d) <= 0:
                continue
            ss.append(log_slope(d))
        ss.sort()
        return ss[len(ss) // 2] if ss else 0.0

    est = [g for g in games if num(g.get("visits")) >= 25000]
    a = sum(sum(daily_of(g)[-7:]) for g in est)
    b = sum(sum(daily_of(g)[:7]) for g in est)
    est_ratio = (a + 1.0) / (b + 1.0)
    return {"tot_slope": tot_slope, "est_med": med_slope(est), "est_ratio": est_ratio}


def xvec(f, sf):
    d = f["d"]
    n = len(d)
    last7 = sum(d[-7:])
    prev7 = sum(d[-14:-7]) if n >= 14 else (sum(d[:-7]) if n > 7 else 0)
    g7 = math.log((last7 + 7) / (prev7 + 7)) if n >= 8 else f["slope"] * 7
    inc = sum(1 for i in range(max(1, n - 7), n) if d[i] >= d[i - 1])
    tot = max(1, min(7, n - 1)) if n > 1 else 1
    cons = inc / tot if n > 1 else 0.5
    need = 100000.0 - f["v"]
    req = need / (30.0 * max(f["last3"], 1.0))
    q = f["favr"] * 8.0 + f["sess"] / 15.0
    min3 = min(d[-3:]) if n >= 3 else (d[-1] if d else 0)
    sl_all, corr_all, t_all = trend_stats(d)
    sl7, corr7, _t7 = trend_stats(d[-7:]) if n >= 4 else (sl_all, corr_all, t_all)
    rel = min(1.0, n / 10.0)
    launch = 1.0 if f["age"] < 14 else 0.0
    very_new = 1.0 if f["age"] <= 2 else 0.0
    mean_active = sum(d) / n if n else 0.0
    return [
        math.log1p(f["last3"]),
        math.log1p(f["last7"]),
        g7,
        sl7 * 7 * rel,
        sl_all * 7 * rel,
        corr_all,
        t_all,
        math.log(max(f["acc"], 0.05)),
        f["favr"] * 10,
        f["sess"] / 10.0,
        q,
        -math.log(max(req, 0.01)),
        math.log(max(f["age"], 1)),
        launch,
        very_new,
        very_new * math.log1p(f["last3"]),
        f["spike"],
        cons,
        sf["tot_slope"] * 7,
        sf["est_med"] * 7,
        math.log(max(sf["est_ratio"], 0.01)),
        g7 * q,
        math.log1p(f["last3"]) * g7,
        math.log1p(min3),
        math.log1p(f["last3"]) * q / 3,
        sl_all * q * 7 * rel,
        math.log1p(f["v"]) / 3,
        f["last"] / max(f["last3"], 1.0),
        math.log1p(mean_active),
        corr7,
        sl_all * math.log1p(f["last3"]),
    ]


def breakout_prob(f, sf):
    x = xvec(f, sf)
    z = BIAS + sum(WEIGHTS[j] * (x[j] - MEANS[j]) / SDS[j] for j in range(len(WEIGHTS)))
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []
    # Dedupe by id, last record wins (matches the checker's visits map).
    by_id = {}
    order = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if isinstance(gid, int) and not isinstance(gid, bool):
            gid = str(gid)
        if not isinstance(gid, str) or not gid:
            continue
        if gid not in by_id:
            order.append(gid)
        by_id[gid] = g
    uniq = [by_id[gid] for gid in order]
    sf = snap_feats(uniq)
    if sf["tot_slope"] < 0.01 and sf["est_med"] < -0.01:
        return []
    scored = []
    for gid in order:
        g = by_id[gid]
        if not num(g.get("visits")) < 25000:
            continue
        scored.append((breakout_prob(game_feats(g), sf), gid))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = int(round(sum(p for p, _ in scored) * 1.2))
    k = max(1, min(10, k))
    return [gid for _, gid in scored[:k]]


def write_answer(path, picks):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    if len(sys.argv) >= 3:
        in_dir, out_dir = sys.argv[1], sys.argv[2]
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        return 0
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if not names:
        try:
            write_answer(os.path.join(out_dir, "answer.out"), [])
        except OSError:
            pass
        return 0
    for name in names:
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        picks = []
        try:
            with open(os.path.join(in_dir, name), "rb") as fh:
                snapshot = json.loads(fh.read().decode("utf-8-sig"))
            picks = rank_snapshot(snapshot)
        except Exception:
            picks = []
        try:
            write_answer(out_path, picks)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
