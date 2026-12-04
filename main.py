#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible Roblox games most likely to pass
100,000 visits within 30 days after the snapshot.

Reads one snapshot JSON from $MAKEFUN_INPUT_DIR/<id>.in (default /input)
and writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default
/output).  Pure Python 3 stdlib, deterministic, no network, no randomness.

Method (fitted offline on the 12 public practice snapshots):
  * Week kind is estimated from the snapshot itself: the median
    last-7-days / previous-7-days daily-visit ratio of established
    (visits >= 25,000) games.  No-breakout weeks drift down hard
    (median ~0.84-0.87) vs quiet ~0.92-0.97, normal ~1.0, viral ~1.2,
    so below 0.89 we emit an empty list (empty scores 1 there, any
    pick scores 0).
  * Each eligible game gets a breakout probability from a logistic
    regression on sustained-growth features: log-linear daily-visit
    slope over 14 days, recent level (last 1/3 days), a decayed
    30-day projection and its margin over the visits still needed to
    reach 100k, momentum, favorites share, session length, age, and
    the week-kind proxy.  Single-day spikes are penalised hard
    (spike-then-fade is the named trap).
  * Picks are emitted in decreasing probability, only above 0.10,
    capped per week kind (quiet 4, normal 7, viral 10) because extra
    picks past the breakout count dilute the nDCG score.
"""
import json
import math
import os
import sys

# --- fitted weights: logistic regression (L2=1.0) on the 12 practice weeks ---
# feature order must match _features() below.
KEYS = ("slope", "slope7", "log_r7s", "log_r3s", "mom", "elev", "log_last3",
        "log_last1", "log_proj", "proj_margin", "fav", "sess", "log_age",
        "young", "wk", "spike", "nz")
W = (0.547862, -1.069937, -0.290569, 0.202038, 1.018944, 0.857358, 0.353758,
     0.551601, 0.707933, 0.657069, 0.448530, 0.364490, -0.603761, 0.447627,
     0.781083, -1.204381, 0.628747)
MU = (0.015252, 0.014552, 0.029205, 0.008453, 0.014919, 0.270454, 4.712229,
      4.727516, 8.015774, -3.431208, 0.052467, 13.898710, 3.572775, 0.143656,
      1.005957, 2.789745, 11.931613)
SD = (0.086941, 0.143073, 1.194775, 1.005817, 0.309001, 0.640228, 1.546112,
      1.571009, 2.138705, 2.164254, 0.029847, 7.748136, 1.581743, 0.350740,
      0.138135, 2.210448, 4.027760)
B0 = -6.2961970598051185

P_MIN = 0.10          # emit only picks with P(breakout) >= this
WK_EMPTY = 0.89       # below this median established growth -> no-breakout week
KMAX = (4, 7, 10)     # quiet, normal, viral


def _log_slope(d):
    """Slope of log(daily visits) vs day index over days with visits > 0."""
    xs, ys = [], []
    for i, v in enumerate(d):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = sum((x - xm) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def _mean(d, a, b):
    s = d[a:b]
    return sum(s) / len(s) if s else 0.0


def _features(g, wk):
    d = [float(x) for x in g.get("daily_visits") or []]
    n = len(d)
    visits = g.get("visits") or 0
    last1 = d[-1] if d else 0.0
    last3 = _mean(d, -3, n)
    last7 = _mean(d, -7, n) if n >= 7 else _mean(d, 0, n)
    prev7 = _mean(d, -14, -7) if n >= 14 else _mean(d, 0, max(n - 7, 1))
    prev3 = _mean(d, -6, -3)
    mean = sum(d) / n if n else 0.0
    fav = min(g.get("favorites") or 0, visits) / visits if visits > 0 else 0.0
    # Favorites share in the practice snapshots tops out at ~0.20; clamp
    # so a (legal but out-of-distribution) share near 1.0 cannot blow up
    # the standardised score and force a junk pick.
    fav = min(max(fav, 0.0), 0.20)
    nz = sum(1 for v in d if v > 0)
    s = _log_slope(d)
    sc = min(max(s, 0.0), 0.20)
    proj = last3 * sum(math.exp(sc * t) * math.exp(-t / 20.0) for t in range(30))
    log_proj = math.log1p(proj)
    need = max(100000 - visits, 1)
    age = max(g.get("days_since_release") or 1, 1)
    return (
        s,
        _log_slope(d[-7:]),
        math.log(min(last7 / max(prev7, 50.0), 10.0)),
        math.log(min(last3 / max(prev3, 30.0), 10.0)),
        math.log(max(last1 / max(last3, 1.0), 0.05)),
        math.log(max(last3 / max(mean, 1.0), 0.05)),
        math.log1p(last3),
        math.log1p(last1),
        log_proj,
        log_proj - math.log(need),
        fav,
        float(g.get("avg_session_min") or 0.0),
        math.log(age),
        1.0 if age <= 5 else 0.0,
        wk,
        min(max(d) / max(mean, 1.0), 10.0) if d else 0.0,
        float(nz),
    )


def _week_kind(games):
    """Median last7/prev7 daily-visit ratio of established games."""
    ratios = []
    for g in games:
        if (g.get("visits") or 0) < 25000:
            continue
        d = [float(x) for x in g.get("daily_visits") or []]
        n = len(d)
        if n < 7:
            continue
        prev7 = _mean(d, -14, -7) if n >= 14 else _mean(d, 0, max(n - 7, 1))
        last7 = _mean(d, -7, n)
        ratios.append(last7 / max(prev7, 1.0))
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def rank(snapshot):
    games = snapshot.get("games") or []
    wk = _week_kind(games)
    if wk < WK_EMPTY:
        return []
    kind = 0 if wk < 0.99 else (1 if wk < 1.10 else 2)
    scored = []
    for g in games:
        visits = g.get("visits")
        gid = g.get("id")
        if not isinstance(gid, str) or not isinstance(visits, (int, float)):
            continue
        if visits >= 25000:
            continue
        feats = _features(g, wk)
        z = B0
        for w, mu, sd, x in zip(W, MU, SD, feats):
            # Clip each standardised input: a legal but far-out-of-
            # distribution value must not dominate the score.
            zs = (x - mu) / sd
            zs = -5.0 if zs < -5.0 else (5.0 if zs > 5.0 else zs)
            z += w * zs
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= P_MIN][:KMAX[kind]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    # argv override is only a local-testing convenience; the grader
    # invokes with no arguments and the env vars above.
    in_path = None
    out_path = None
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_path = sys.argv[1]
    if in_path is None:
        try:
            names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        except OSError:
            names = []
        if not names:
            return 0
        in_path = os.path.join(in_dir, names[0])
    stem = os.path.basename(in_path)
    if stem.endswith(".in"):
        stem = stem[:-3]
    if out_path is None:
        out_path = os.path.join(out_dir, stem + ".out")
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        if isinstance(snapshot, dict):
            ranked = rank(snapshot)
    except Exception:
        ranked = []
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked[:10]}) + "\n")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
