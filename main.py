#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and
writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
The grader runs `python3 -P -s main.py` with no arguments. Standard library
only; deterministic; never crashes on malformed input (it answers []).

Method (re-derived from the settled design): a logistic-regression
breakout forecaster with 17 features, fitted offline on the 12 public
practice snapshots. The week kind is read off the snapshot itself: the
median last7/prev7 daily-visit ratio of established (>=25k visits) games.
Weeks slower than 0.89 get an empty list (nothing breaks out there).
Otherwise every eligible game (visits < 25,000) is scored, games with
P >= 0.10 are kept likeliest-first, capped by week kind (quiet 4, normal 7,
viral 10).

Features, in order: 14-day log daily-visit slope; 7-day log slope; log of
last7/prev7 (prev7 floored at 50, ratio capped at 10); log of last3/prev3
(prev3 floored at 30, capped at 10); momentum log(last1/last3, floored at
0.05); elevation log(last3/14-day mean, floored at 0.05); log1p(last3);
log1p(last1); log1p(decayed 30-day projection); projection margin
(log projection - log(100000 - visits)); favorites share (clamped to 0.20);
avg session minutes; log(age in days); young flag (age <= 5); week-kind
proxy; spike ratio max(daily)/mean capped at 10; count of nonzero days.
Slopes are ordinary-least-squares slopes of log1p(daily visits) against
day index, taken over days with visits only: days before a game's release
are zeros and would otherwise inflate young games' slopes tenfold.
Each feature is standardised with the fitted MU/SD below and clipped to
+/-5 sigma before the dot product; the fitted intercept is B0.
"""
import json
import math
import os
import sys

# Fitted offline on the 12 public practice snapshots (pure-Python IRLS,
# L2 = 1.0, 2325 eligible games, 68 breakouts). MU/SD are the practice-pool
# mean and population standard deviation per feature; W/B0 are the fitted
# logistic-regression weights and intercept.
MU = [0.01598563820026616, 0.015291677008927832, 0.029204709765477878,
      0.00845323192437518, 0.014919221354207087, 0.2704540900839044,
      4.7122287438902815, 4.727516067341347, 8.056951312797253,
      -3.3918539817748634, 0.05246721000601697, 13.898709677419355,
      3.5727746340272715, 0.14365591397849461, 0.9865877055010306,
      2.7897447354706206, 11.931612903225806]
SD = [0.10017538114709998, 0.15100927287806196, 1.1947746864877442,
      1.005816536326081, 0.3090007119423581, 0.6402275742938409,
      1.5461124279882392, 1.5710085786189392, 2.182019614012703,
      2.2083988411728392, 0.029846974926636682, 7.74813570720197,
      1.581743115502804, 0.3507404914712557, 0.1261385143441252,
      2.210448111489743, 4.027759934096771]
W = [0.8323771670570189, -1.175193168652874, -0.22180291902806917,
     0.07746302422856391, 0.9745972944213629, 1.1841915805440377,
     0.5258685750736118, 0.7131978549646327, 0.4802302475483514,
     0.46185355356373886, 0.4763237376494616, 0.3259033235174671,
     -0.7037092431418849, 0.4613174774188757, 0.7908439401098438,
     -1.3049309514578116, 0.9093958683561194]
B0 = -6.439309182736956

P_MIN = 0.10
WK_EMPTY = 0.89
CAPS = (4, 7, 10)  # quiet, normal, viral

# Decay weights of the 30-day projection, exp(-t/20) for t = 0..29.
# Precomputed once: every game's projection reuses them instead of
# recomputing 30 exponentials per game.
DECAY = [math.exp(-t / 20.0) for t in range(30)]


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(vals):
    """OLS slope of log1p(daily) vs day index, over days with visits only."""
    pts = [(t, math.log1p(v)) for t, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0
    mt = sum(t for t, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    num = 0.0
    den = 0.0
    for t, y in pts:
        num += (t - mt) * (y - my)
        den += (t - mt) * (t - mt)
    return num / den if den else 0.0


def _ratio(num, den_floor, cap):
    r = num / den_floor if den_floor > 0 else 1.0
    if r > cap:
        r = cap
    return r


def week_proxy(games):
    """Median last7/prev7 ratio over established games; 1.0 if none."""
    rs = []
    for g in games:
        try:
            if g["visits"] < 25000:
                continue
            d = g.get("daily_visits") or []
            if len(d) < 7:
                continue
            last7 = _mean(d[-7:])
            prev7 = _mean(d[-14:-7]) if len(d) >= 14 else last7
            rs.append(_ratio(last7, max(prev7, 50.0), 10.0))
        except Exception:
            continue
    if not rs:
        return 1.0
    rs.sort()
    m = len(rs)
    if m % 2 == 1:
        return rs[m // 2]
    return 0.5 * (rs[m // 2 - 1] + rs[m // 2])


def features(g, wk):
    d = list(g.get("daily_visits") or [])
    if not d:
        d = [0]
    s14 = _slope(d)
    s7 = _slope(d[-7:])
    last7 = _mean(d[-7:])
    prev7 = _mean(d[-14:-7]) if len(d) >= 14 else last7
    f3 = math.log(max(_ratio(last7, max(prev7, 50.0), 10.0), 1e-9))
    last3 = _mean(d[-3:])
    prev3 = _mean(d[-6:-3]) if len(d) >= 6 else last3
    f4 = math.log(max(_ratio(last3, max(prev3, 30.0), 10.0), 1e-9))
    mom = (d[-1] / last3) if last3 > 0 else 1.0
    if mom < 0.05:
        mom = 0.05
    f5 = math.log(mom)
    mean14 = _mean(d)
    elev = (last3 / mean14) if mean14 > 0 else 1.0
    if elev < 0.05:
        elev = 0.05
    f6 = math.log(elev)
    f7 = math.log1p(last3)
    f8 = math.log1p(d[-1])
    sc = s14
    if sc < 0.0:
        sc = 0.0
    if sc > 0.20:
        sc = 0.20
    s = 0.0
    for t in range(30):
        s += math.exp(sc * t) * DECAY[t]
    proj = last3 * s
    f9 = math.log1p(proj)
    visits = g["visits"]
    f10 = math.log(max(proj, 1e-9)) - math.log(max(100000 - visits, 1))
    fav = (g["favorites"] / visits) if visits > 0 else 0.0
    if fav > 0.20:
        fav = 0.20
    if fav < 0.0:
        fav = 0.0
    f11 = fav
    f12 = float(g["avg_session_min"])
    age = g["days_since_release"]
    f13 = math.log(age) if age > 0 else 0.0
    f14 = 1.0 if age <= 5 else 0.0
    f15 = wk
    spike = (max(d) / mean14) if mean14 > 0 else 1.0
    if spike > 10.0:
        spike = 10.0
    f16 = spike
    f17 = float(sum(1 for v in d if v > 0))
    return [s14, s7, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14,
            f15, f16, f17]


def probability(g, wk):
    f = features(g, wk)
    z = B0
    for wi, fi, mi, si in zip(W, f, MU, SD):
        x = (fi - mi) / si
        if x > 5.0:
            x = 5.0
        elif x < -5.0:
            x = -5.0
        z += wi * x
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_games(games):
    """Return the ranked list of eligible game ids for one snapshot."""
    try:
        wk = week_proxy(games)
    except Exception:
        wk = 1.0
    if wk < WK_EMPTY:
        return []
    if wk < 0.99:
        cap = CAPS[0]
    elif wk < 1.10:
        cap = CAPS[1]
    else:
        cap = CAPS[2]
    scored = []
    seen = set()
    for g in games:
        try:
            gid = g["id"]
            if gid in seen:
                continue
            seen.add(gid)
            if g["visits"] >= 25000:
                continue
            p = probability(g, wk)
        except Exception:
            continue
        if p >= P_MIN:
            scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:cap]]


def answer_for(path):
    """Read one snapshot file, return its ranked list (never raises)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        games = snap.get("games") or []
        if not isinstance(games, list):
            return []
        return rank_games(games)
    except Exception:
        return []


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return 0
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    for name in names:
        if not name.endswith(".in"):
            continue
        case = name[:-3]
        ranked = answer_for(os.path.join(in_dir, name))
        out_path = os.path.join(out_dir, case + ".out")
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump({"ranked": ranked}, fh, separators=(",", ":"))
                fh.write("\n")
            try:
                os.chmod(out_path, 0o644)
            except Exception:
                pass
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
