# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A pure-stdlib Python 3.13 program that reads one snapshot of Roblox game
records and ranks the under-25,000-visit games most likely to pass 100,000
visits within the following 30 days. Entry for the
[make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 total, 15 paid places).

## How it works

1. **Week-kind calibration.** The week kind is not in the snapshot, but it
   shows in the data: the median last-7-days / previous-7-days daily-visit
   ratio of established (≥25,000 visits) games separates no-breakout weeks
   (~0.84–0.87) from quiet (~0.92–0.97), normal (~1.0) and viral (~1.2)
   weeks. Below 0.89 the program emits an empty list — on a no-breakout
   week an empty list scores 1 and any pick scores 0.
2. **Breakout probability.** Each eligible game is scored by a logistic
   regression (fitted offline on the 12 public practice snapshots) on
   sustained-growth features: log-linear daily-visit slope over 14 days,
   recent level (last 1 and 3 days), a decayed 30-day projection and its
   margin over the visits still needed to reach 100k, momentum,
   favorites share, session length, age, and the week-kind proxy.
   Single-day spikes are penalised hard — spike-then-fade is the trap.
3. **Disciplined emission.** Picks are emitted in decreasing probability,
   only above 0.10, capped per week kind (quiet 4, normal 7, viral 10):
   extra picks past the breakout count dilute the nDCG score.

## Results (kit reference checker, bar 0.4)

| case | score | | case | score |
|------|-------|-|------|-------|
| ex1  | 1.000 pass | | p07 | 0.479 pass |
| p01  | 0.000 fail | | p08 | 1.000 pass |
| p02  | 0.586 pass | | p09 | 0.770 pass |
| p03  | 0.637 pass | | p10 | 1.000 pass |
| p04  | 0.292 fail | | p11 | 1.000 pass |
| p05  | 0.412 pass | | p12 | 1.000 pass |
| p06  | 0.586 pass | | | |

11/13 public examples pass at bar 0.4 (10/12 practice + ex1). Leave-one-case-out
re-tuning gives 10/12 practice passes with mean score 0.659, so the result is
not an artefact of fitting on the evaluated week. Every case runs in ~50 ms
(cap 2,000 ms) and two runs are byte-identical.

Known weakness: quiet weeks with only 2 breakouts (p01) — both breakouts
there are near-invisible (one 3-day-old launch, one game that barely crosses
100k) — and a few breakouts are flat at snapshot and start rising only
afterwards, which nothing in the snapshot can show.

## How to run & test

```sh
# single case, grader layout
mkdir -p /tmp/uv_in /tmp/uv_out
cp <kit>/examples/input/p08.in /tmp/uv_in/
MAKEFUN_INPUT_DIR=/tmp/uv_in MAKEFUN_OUTPUT_DIR=/tmp/uv_out python3 -P -s main.py
cat /tmp/uv_out/p08.out   # {"ranked": [...]}

# score it with the kit's reference checker
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/p08.in <kit>/examples/reference/p08.out /tmp/uv_out/p08.out

# grade locally (needs Docker; unavailable in this sandbox, so the
# reference checker above is the grading evidence instead)
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot https://github.com/Huntter12/undervisited-radar-20261204 --driver docker
```

The program reads `$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`); it never writes beside
itself and never touches stdout as the answer. `main.py` is the only file
that matters: stdlib only, deterministic, no network.
