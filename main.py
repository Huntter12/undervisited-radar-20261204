#!/usr/bin/env python3
"""Undervisited Radar v2 — rank the Roblox games most likely to break out.

Reads one snapshot JSON from $MAKEFUN_INPUT_DIR/<id>.in and writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out. Stdlib only, no network,
deterministic, well inside the 2 s per-case cap.

Model: logistic regression over 24 features, fitted (IRLS, L2=1.0) on the 12
public practice weeks. The 17 base features capture slope, momentum,
elevation, a decayed 30-day projection to the 100k bar, favorites share,
session length, age and the week kind; the 5 v2 features add
sustained-vs-spike discrimination — how recent the week's max day is, how
consistently the last week sits above the 14-day median, late-week vs
mid-week momentum, and whether favorites share and session length
corroborate the growth (a real breakout's do; a one-day spike's do not).

Week kind comes from the snapshot itself: the median last7/prev7 daily-visit
ratio of established (>=25k visits) games. Below 0.89 the platform is in a
no-breakout week and the answer is empty. Emission is P >= 0.08 with a cap
of 4 / 7 / 10 picks for quiet / normal / viral weeks.
"""

import json
import math
import os
import statistics
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

ELIGIBLE_MAX = 25000
BREAKOUT_BAR = 100000
EMIT_MIN_P = 0.08
NONE_WEEK_MAX = 0.89
QUIET_MAX = 0.99
NORMAL_MAX = 1.10
CAP_QUIET = 4
CAP_NORMAL = 7
CAP_VIRAL = 10
CLIP = 5.0
SLOPE_CLIP = 0.20

# Fitted on the 12 public practice weeks (2,325 eligible games, 68 breakouts).
# Order: slope14, slope7, log75, log33, momentum, elevation, log1p_last3,
# log1p_last1, log_proj, margin, fav_share, session, log_age, young, wk,
# spike, nz_count, recency_max, frac_above, log_last3_mid7, fav_x_growth,
# sess_x_growth, maxshare7, cv_nz7.
MU = (
    0.016294, 0.015594, 0.561804, 0.218246, 0.014919, 0.270454,
    5.790997, 4.727516, 8.064241, -3.382741, 0.052467, 13.898710,
    3.572775, 0.143656, 1.005690, 2.789745, 11.931613, 2.699355,
    0.469451, 0.098326, 0.036184, 9.464636, 0.268539, 0.294106,
)
SD = (
    0.101134, 0.152121, 0.991806, 0.898462, 0.309001, 0.640228,
    1.573843, 1.571009, 2.184569, 2.208393, 0.029847, 7.748136,
    1.581743, 0.350740, 0.138228, 2.210448, 4.027760, 2.212462,
    0.268869, 1.242665, 0.057227, 14.848242, 0.169400, 0.329076,
)
W = (
    +0.708763, -0.680895, -0.221363, +0.491970, +0.515291, +1.321697,
    +0.663524, +0.764550, +0.636196, +0.576229, +0.387756, +0.189614,
    -0.031494, +0.347123, +0.859018, -1.377958, +1.277884, +0.128568,
    -0.154650, -0.621002, +0.124303, +0.244400, +1.076638, -1.364989,
)
B = -6.593688660100438

DECAY = tuple(math.exp(-t / 20.0) for t in range(30))


def _ols_slope(xs, ys):
    """Least-squares slope of ys on xs; 0.0 when fewer than two points."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _visits_only_slope(daily, lo, hi):
    """Log-linear slope over days with visits, indices [lo, hi)."""
    xs = []
    ys = []
    for i in range(lo, hi):
        if 0 <= i < len(daily) and daily[i] > 0:
            xs.append(float(i))
            ys.append(math.log(daily[i]))
    return _ols_slope(xs, ys)


def week_proxy(games):
    """Median last7/prev7 ratio of established games; 1.0 if unknowable."""
    ratios = []
    for g in games:
        daily = g.get("daily_visits") or []
        if (g.get("visits") or 0) >= ELIGIBLE_MAX and len(daily) == 14:
            prev7 = sum(daily[:7])
            last7 = sum(daily[7:])
            if prev7 >= 50:
                ratios.append(last7 / prev7)
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def features(game, wk):
    """The 22 model features, in MU/SD/W order."""
    daily = list(game.get("daily_visits") or [])
    n = len(daily)
    visits = game.get("visits") or 0
    fav = game.get("favorites") or 0
    sess = game.get("avg_session_min") or 0.0
    age = game.get("days_since_release") or 1

    last7 = daily[-7:] if n >= 7 else list(daily)
    prev7 = daily[-14:-7] if n >= 14 else daily[:max(0, n - 7)]
    last3 = last7[-3:] if len(last7) >= 3 else list(last7)
    s7 = sum(last7)
    sp7 = sum(prev7)
    s3 = sum(last3)
    mean3 = s3 / len(last3) if last3 else 0.0
    mean14 = sum(daily) / n if n else 0.0
    nz14 = [x for x in daily if x > 0]
    nz7 = [x for x in last7 if x > 0]
    med_nz = statistics.median(nz14) if nz14 else 0.0

    slope14 = _visits_only_slope(daily, 0, n)
    slope7 = _visits_only_slope(daily, max(0, n - 7), n)
    log75 = math.log(min(max(s7, 1) / max(sp7, 50), 10.0))
    prev3 = daily[-6:-3] if n >= 6 else daily[:max(0, n - 3)]
    log33 = math.log(min(max(s3, 1) / max(sum(prev3), 30), 10.0))
    momentum = math.log(max(last7[-1] / max(mean3, 1.0), 0.05)) if last7 else math.log(0.05)
    elevation = math.log(max(mean3 / max(mean14, 1.0), 0.05))

    sl = min(max(slope14, 0.0), SLOPE_CLIP)
    proj = mean3 * sum(math.exp(sl * t) * DECAY[t] for t in range(30))
    log_proj = math.log(max(proj, 1.0))
    margin = log_proj - math.log(max(BREAKOUT_BAR - visits, 1))

    fav_share = min(fav / visits, 0.20) if visits > 0 else 0.0
    spike = min(max(daily) / mean14, 10.0) if mean14 > 0 else 0.0
    nz_count = float(len(nz14))

    # --- v2 sustained-vs-spike features ---
    if last7:
        mx = max(last7)
        imax = len(last7) - 1 - last7[::-1].index(mx)
        recency_max = float(len(last7) - 1 - imax)
    else:
        recency_max = 6.0
    frac_above = (sum(1 for x in nz7 if x > med_nz) / len(nz7)) if nz7 else 0.0
    if len(last7) >= 4:
        mid7 = sum(last7[:4])
    elif len(last7) > 3:
        mid7 = sum(last7[:-3])
    else:
        mid7 = 0
    log_last3_mid7 = math.log(max(s3, 1) / max(mid7, 30))
    growth_pos = max(0.0, log75)
    fav_x_growth = fav_share * growth_pos
    sess_x_growth = sess * growth_pos
    # H-v2(a): share of last-7 visits on the single max day.
    maxshare7 = (max(last7) / s7) if s7 > 0 else 0.0
    # H-v2(b): coefficient of variation over the nonzero last-7 days.
    if len(nz7) > 1 and sum(nz7) > 0:
        cv_nz7 = statistics.pstdev(nz7) / (sum(nz7) / len(nz7))
    else:
        cv_nz7 = 0.0

    return (
        slope14, slope7, log75, log33, momentum, elevation,
        math.log1p(s3), math.log1p(last7[-1]) if last7 else 0.0,
        log_proj, margin, fav_share, float(sess),
        math.log(max(age, 1)), 1.0 if age <= 5 else 0.0,
        wk, spike, nz_count,
        recency_max, frac_above, log_last3_mid7, fav_x_growth, sess_x_growth,
        maxshare7, cv_nz7,
    )


def breakout_probability(game, wk):
    feats = features(game, wk)
    z = B
    for x, mu, sd, w in zip(feats, MU, SD, W):
        zs = (x - mu) / sd
        if zs > CLIP:
            zs = CLIP
        elif zs < -CLIP:
            zs = -CLIP
        z += w * zs
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list) or not games:
        return []
    wk = week_proxy(games)
    if wk < NONE_WEEK_MAX:
        return []
    if wk < QUIET_MAX:
        cap = CAP_QUIET
    elif wk < NORMAL_MAX:
        cap = CAP_NORMAL
    else:
        cap = CAP_VIRAL
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        if (g.get("visits") or 0) >= ELIGIBLE_MAX:
            continue
        p = breakout_probability(g, wk)
        if p >= EMIT_MIN_P:
            scored.append((-p, gid))
    scored.sort()
    return [gid for _, gid in scored[:cap]]


def process_file(in_path, out_path):
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
        os.chmod(out_path, 0o644)
    except Exception:
        pass


def main():
    try:
        names = sorted(
            name for name in os.listdir(INPUT_DIR) if name.endswith(".in")
        )
    except Exception:
        names = []
    for name in names:
        stem = name[:-3]
        process_file(
            os.path.join(INPUT_DIR, name),
            os.path.join(OUTPUT_DIR, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
