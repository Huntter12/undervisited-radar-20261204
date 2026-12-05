#!/usr/bin/env python3
"""Undervisited Radar v3 — rank the eligible games most likely to pass
100,000 visits within 30 days.

Logistic regression (24 features, L2=1.0, IRLS fit on the 12 public
practice weeks) over each eligible game's 14 daily visit counts, its
favorites share and session length, plus a week-kind proxy read off the
snapshot itself (median last7/prev7 ratio of established games).

v3 changes vs v2 (diagnosed from the blind-round-2 score, 84 = 14 of 15
breakout weeks passed and 0 of 2 no-breakout weeks):
  * projection slope fixed: the visits-only slope is shrunk by the
    nonzero-day count (s * nnz/(nnz+2)) and clipped at 0.15 before it is
    compounded over 30 days, so a young game whose 2-3 nonzero days
    happen to rise no longer projects ~40x one whose days fall;
  * no-breakout gate doubled: emit [] when the established-median drift
    is below 0.89 OR the all-games median drift is below 0.915. Practice
    no-breakout weeks sit at 0.84-0.87 / 0.86-0.89 and quiet weeks at
    0.92-0.97 / 0.95-0.98, so both thresholds sit mid-gap; the second
    statistic is a partly independent read of the same week drift.
Emission: P >= 0.08, cap quiet 4 / normal 7 / viral 10 by week proxy.

Stdlib only. Reads $MAKEFUN_INPUT_DIR/<id>.in, writes {"ranked": [...]}
to $MAKEFUN_OUTPUT_DIR/<id>.out. Deterministic, no network, no writes
beside the program.
"""
import json
import math
import os
import statistics

MU = [0.014067, 0.011902, 0.561804, 0.218246, -1.083693, 1.369066,
      5.790997, 4.727516, 7.917505, -3.531301, 0.052467, 13.89871,
      3.572775, 0.143656, 1.005453, 2.789745, 11.931613, 5.462796,
      0.469451, 0.059395, 0.029898, 7.788926, 0.268539, 0.294106]
SD = [0.075544, 0.11271, 0.991806, 0.898462, 0.309001, 0.640228,
      1.573843, 1.571009, 1.988341, 2.017552, 0.029847, 7.748136,
      1.581743, 0.35074, 0.138133, 2.210448, 4.02776, 4.712191,
      0.268869, 0.981228, 0.062525, 16.26704, 0.1694, 0.329076]
W = [0.930904, -0.552827, -0.254673, -0.195588, 0.502163, 0.946942,
     0.55832, 0.655711, 0.670664, 0.638023, 0.403125, 0.21086,
     -0.05871, 0.417691, 0.847874, -1.403788, 1.091974, -0.018863,
     -0.274529, 0.082545, 0.152438, 0.178034, 1.045953, -1.265458,
     -6.568526]
CLIP, SHRINK_K, FLOOR = 0.15, 2.0, 0.08
GATE_MED, GATE_ALL = 0.89, 0.915
CAPS = (4, 7, 10)


def _slope(days):
    pts = [(i, math.log(v)) for i, v in enumerate(days) if v and v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _median_ratio(games, established_only):
    rs = []
    for g in games:
        if established_only and (g.get("visits") or 0) < 25000:
            continue
        d = g.get("daily_visits") or []
        if len(d) < 14:
            continue
        p7 = sum(d[-14:-7])
        if p7 > 0:
            rs.append(sum(d[-7:]) / p7)
    return statistics.median(rs) if rs else 1.0


def _features(g, wk):
    d = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    fav = g.get("favorites") or 0
    sess = g.get("avg_session_min") or 0.0
    age = g.get("days_since_release") or 1
    n = len(d)
    last7 = sum(d[-7:])
    prev7 = sum(d[-14:-7]) if n >= 14 else 0
    last3 = sum(d[-3:])
    prev3 = sum(d[-6:-3]) if n >= 6 else 0
    last1 = d[-1] if d else 0
    mean14 = sum(d) / n if n else 0.0
    s14 = _slope(d)
    s7 = _slope(d[-7:])
    nz_all = sum(1 for v in d if v and v > 0)
    nz7 = [v for v in d[-7:] if v and v > 0]
    s14 = s14 * nz_all / (nz_all + SHRINK_K)
    s7 = s7 * len(nz7) / (len(nz7) + SHRINK_K)
    g7 = math.log(min(max(last7, 1) / max(prev7, 50), 10.0))
    g3 = math.log(min(max(last3, 1) / max(prev3, 30), 10.0))
    sc = min(max(s14, 0.0), CLIP)
    proj = (last3 / 3.0) * sum(math.exp(sc * t) * math.exp(-t / 20.0)
                               for t in range(30))
    favshare = min(fav / visits, 0.20) if visits > 0 else 0.0
    nz = [v for v in d if v and v > 0]
    med_nz = statistics.median(nz) if nz else 0.0
    frac_above = (sum(1 for v in nz7 if v > med_nz) / len(nz7)) if nz7 else 0.0
    mid7 = sum(d[-7:-3]) if n >= 7 else 0
    if len(nz7) >= 2:
        m7 = sum(nz7) / len(nz7)
        cv = (math.sqrt(sum((v - m7) ** 2 for v in nz7) / len(nz7)) / m7
              if m7 else 0.0)
    else:
        cv = 0.0
    recency = (n - 1 - max(range(n), key=lambda i: d[i])) if d else 0
    return [
        s14, s7, g7, g3,
        math.log(max(last1, 0.05) / max(last3, 0.05)),
        math.log(max(last3, 0.05) / max(mean14, 0.05)),
        math.log1p(last3), math.log1p(last1), math.log1p(proj),
        math.log(max(proj, 1.0)) - math.log(max(100000 - visits, 1)),
        favshare, sess, math.log(max(age, 1)), 1.0 if age <= 5 else 0.0,
        wk,
        min((max(d) / mean14) if mean14 > 0 else 0.0, 10.0),
        float(len(nz)), float(recency), frac_above,
        math.log(min(max(last3, 1) / max(mid7, 1), 10.0)),
        favshare * g7, sess * g7,
        (max(d[-7:]) / last7) if last7 > 0 else 0.0, cv,
    ]


def _score(g, wk):
    f = _features(g, wk)
    z = W[-1] + sum(W[j] * (f[j] - MU[j]) / SD[j] for j in range(24))
    z = max(min(z, 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap):
    games = snap.get("games") or []
    wk = _median_ratio(games, True)
    wk_all = _median_ratio(games, False)
    if wk < GATE_MED or wk_all < GATE_ALL:
        return []
    scored = [(g["id"], _score(g, wk)) for g in games
              if (g.get("visits") or 0) < 25000 and g.get("id")]
    scored.sort(key=lambda t: (-t[1], t[0]))
    kind = 0 if wk < 0.99 else (1 if wk < 1.10 else 2)
    return [gid for gid, p in scored if p >= FLOOR][:CAPS[kind]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        cid = name[:-3]
        out_path = os.path.join(out_dir, cid + ".out")
        ranked = []
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                snap = json.load(fh)
            if isinstance(snap, dict):
                ranked = rank_snapshot(snap)
        except Exception:
            ranked = []
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}))
            os.chmod(out_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
