#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from $MAKEFUN_INPUT_DIR/<id>.in and writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out. The grader runs
`python3 -P -s main.py` with no arguments, the program directory read-only,
no network. Stdlib only.

Method: logistic regression (17 features, L2=1.0) fitted offline on the 12
public practice weeks. The week kind is read off the snapshot itself (median
last7/prev7 ratio of established games); a dead week (ratio < 0.89) answers
[]. Otherwise games with P(breakout) >= 0.10 are emitted, likeliest first,
capped by week kind (quiet 4 / normal 7 / viral 10).

The fitted weights below come from a fresh IRLS fit run in the build session
(practice pool: 2,325 eligible games, 53 listed breakouts).
"""

import json
import math
import os

# Fitted on the 12 practice weeks (see the build run log). MU/SD standardise
# each feature; W/B0 are the logistic weights and intercept.
MU = (0.01598563820026616, 0.015291677008927832, 0.5618043329326567,
      0.21824589386392482, -1.0836930673139027, 1.369066378752014,
      5.790996679385033, 4.727516067341347, 9.15435005676434,
      -2.2932416931067543, 0.05246721000601697, 13.898709677419355,
      3.5727746340272715, 0.14365591397849461, 1.005453228244942,
      2.7897447354706206, 11.931612903225806)
SD = (0.10017538114709998, 0.15100927287806196, 0.9918056847445458,
      0.8984615054241271, 0.3090007119423581, 0.6402275742938408,
      1.5738433916819519, 1.5710085786189392, 2.183642946294587,
      2.2083988411728392, 0.029846974926636682, 7.74813570720197,
      1.581743115502804, 0.3507404914712557, 0.13813253373011178,
      2.210448111489743, 4.027759934096771)
W = (0.7227202213693338, -0.9562315001743753, -0.35917555731979733,
     -0.08143782273401774, 0.625114886667364, 1.5026360574142166,
     0.4789215798902147, 0.5973731377107001, 0.5018377424583187,
     0.3448700746147199, 0.5168311659915441, 0.13196427265680244,
     -0.6000250189934709, 0.25117029169211724, 0.5247112988146502,
     -1.0764885511261246, 0.6715805706951408)
B0 = -6.157268330917585

P_MIN = 0.10
WK_DEAD = 0.89
CAPS = ((0.99, 4), (1.10, 7))

# Decay weights for the 30-day projection: exp(-t/20), t = 0..29.
DECAY = tuple(math.exp(-t / 20.0) for t in range(30))


def _slope(days):
    """OLS slope of log1p(daily) on the day index, days with visits only.

    Pre-release zero days are excluded: a young game's flat zeros would
    otherwise inflate its slope roughly tenfold.
    """
    pts = [(i, math.log1p(v)) for i, v in enumerate(days) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0.0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _week_kind(games):
    """Median last7/prev7 daily-visit ratio of established (>=25k) games."""
    ratios = []
    for g in games:
        try:
            visits = int(g.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits < 25000:
            continue
        d = [max(0, int(v)) for v in (g.get("daily_visits") or [])]
        if len(d) < 14:
            continue
        ratios.append(sum(d[-7:]) / max(sum(d[-14:-7]), 1))
    if not ratios:
        return 1.0
    ratios.sort()
    m = len(ratios)
    return ratios[m // 2] if m % 2 else 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])


def _features(game, wk):
    d = [max(0, int(v)) for v in (game.get("daily_visits") or [])]
    visits = max(0, int(game.get("visits", 0) or 0))
    fav = max(0, int(game.get("favorites", 0) or 0))
    try:
        sess = float(game.get("avg_session_min", 0.0) or 0.0)
    except (TypeError, ValueError):
        sess = 0.0
    try:
        age = max(1, int(game.get("days_since_release", 1) or 1))
    except (TypeError, ValueError):
        age = 1

    n = len(d)
    last1 = d[-1] if n else 0
    last3 = sum(d[-3:]) if n else 0
    last7 = sum(d[-7:]) if n else 0
    prev7 = sum(d[-14:-7]) if n >= 14 else (sum(d[:-7]) if n > 7 else 0)
    prev3 = sum(d[-6:-3]) if n >= 6 else (sum(d[:-3]) if n > 3 else 0)
    mean_all = (sum(d) / n) if n else 0.0

    slope14 = _slope(d)
    slope7 = _slope(d[-7:]) if n else 0.0
    r7 = last7 / max(prev7, 50)
    r3 = last3 / max(prev3, 30)
    log_r7 = math.log(min(r7, 10.0)) if r7 > 0 else -20.72326583694641
    log_r3 = math.log(min(r3, 10.0)) if r3 > 0 else -20.72326583694641
    momentum = math.log(max(last1 / last3, 0.05)) if last3 > 0 else math.log(0.05)
    elevation = math.log(max(last3 / mean_all, 0.05)) if mean_all > 0 else math.log(0.05)

    # Decayed 30-day projection from the last-3-day level, growth clipped
    # to [0, 0.20]/day and decayed with exp(-t/20).
    s = max(0.0, min(slope14, 0.20))
    proj = last3 * sum(math.exp(s * t) * DECAY[t] for t in range(30))
    log_proj = math.log(max(proj, 1e-9))
    margin = log_proj - math.log(max(100000 - visits, 1))

    fav_share = min(fav / visits, 0.20) if visits > 0 else 0.0
    spike = min((max(d) / mean_all) if mean_all > 0 else 1.0, 10.0)
    nonzero = sum(1 for v in d if v > 0)

    return (slope14, slope7, log_r7, log_r3, momentum, elevation,
            math.log1p(last3), math.log1p(last1), math.log1p(proj), margin,
            fav_share, sess, math.log(age), 1.0 if age <= 5 else 0.0,
            wk, spike, float(nonzero))


def _prob(feats):
    s = B0
    for f, mu, sd, w in zip(feats, MU, SD, W):
        z = (f - mu) / sd
        if z > 5.0:
            z = 5.0
        elif z < -5.0:
            z = -5.0
        s += w * z
    if s > 30.0:
        return 1.0
    if s < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-s))


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    wk = _week_kind(games)
    if wk < WK_DEAD:
        return []
    cap = 10
    for bound, c in CAPS:
        if wk < bound:
            cap = c
            break
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        try:
            visits = int(g.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        p = _prob(_features(g, wk))
        if p >= P_MIN:
            scored.append((-p, gid))
    scored.sort()
    return [gid for _, gid in scored[:cap]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        out_name = name[:-3] + ".out"
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                snapshot = json.load(f)
            ranked = rank(snapshot)
        except Exception:
            ranked = []
        try:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, out_name)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"ranked": ranked}, f)
                f.write("\n")
            # The grader reads the answer file; pin its mode so the result
            # does not depend on the calling shell's umask.
            os.chmod(out_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
