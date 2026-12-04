# Undervisited Radar — sustained-growth breakout forecaster

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Huntter12/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Huntter12/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout**
($500 total, 15 paid places, #1 $151). `main.py` reads one snapshot of
Roblox game records and writes the up-to-10 eligible games (under 25,000
visits) most likely to pass 100,000 visits within the next 30 days,
likeliest first.

## How it works

A logistic-regression breakout forecaster with 17 features, fitted offline
on the 12 public practice snapshots (pure-Python IRLS, L2 = 1.0; 2,325
eligible games, 68 breakouts). The week kind is read off the snapshot
itself — the median last7/prev7 daily-visit ratio of established (>=25k)
games — so a week where nothing breaks out answers `[]` and quiet weeks
are capped at 4 picks, normal weeks at 7, viral weeks at 10.

Features: 14-day and 7-day log daily-visit slopes (OLS on log1p over days
with visits only, so pre-release zero days don't inflate young games);
log last7/prev7 and last3/prev3 ratios with floored denominators; momentum
and elevation; log1p levels; a decayed 30-day projection and its margin to
the 100k bar; favorites share (clamped to 0.20); session length; log age;
a young-game flag; the week-kind proxy; spike ratio; nonzero-day count.
Each feature is standardised and clipped to +/-5 sigma; games with
P >= 0.10 are emitted likeliest-first. The fitted weights live in
`main.py` (MU/SD/W/B0); no data file is shipped.

## Verified replay (reference checker, all 13 public examples)

| case | score | bar | | case | score | bar |
|---|---|---|---|---|---|---|
| ex1 | 1.0000 | 1.0 pass | | p07 | 0.5494 | 0.4 pass |
| p01 | 0.0000 | 0.4 fail | | p08 | 0.9216 | 0.4 pass |
| p02 | 0.2463 | 0.4 fail | | p09 | 0.8553 | 0.4 pass |
| p03 | 0.7654 | 0.4 pass | | p10 | 1.0000 | 0.4 pass |
| p04 | 0.5087 | 0.4 pass | | p11 | 1.0000 | 0.4 pass |
| p05 | 0.4483 | 0.4 pass | | p12 | 1.0000 | 0.4 pass |
| p06 | 0.5667 | 0.4 pass | | | | |

**11/13 pass** (practice mean 0.655). Every case runs in 38–84 ms wall
(cap 2,000 ms) and two runs are byte-identical. Edge cases (empty games,
malformed JSON, no eligible games, empty daily visits, favorites above
visits, missing fields) all exit 0 with a valid `{"ranked": [...]}`.
Reproduced as uid 65534 with a read-only program directory: exit 0,
correct output, output files mode 0644.

## How to run and test

```sh
# one case, grader layout
mkdir -p /tmp/radar-in /tmp/radar-out
cp <kit>/examples/reference/p02.in /tmp/radar-in/p02.in
MAKEFUN_INPUT_DIR=/tmp/radar-in MAKEFUN_OUTPUT_DIR=/tmp/radar-out \
  python3 -P -s main.py
cat /tmp/radar-out/p02.out   # {"ranked":["g16504","g59995","g80392","g39601"]}

# score it with the kit's reference checker
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/reference/p02.in <kit>/examples/reference/p02.out \
  /tmp/radar-out/p02.out
```

`main.py` is standard-library only (Python 3.13 in the grader; verified
under 3.12 here). It reads exactly one snapshot per run and writes only to
`$MAKEFUN_OUTPUT_DIR`.
