# Undervisited Radar — sustained-growth breakout forecaster

[![make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/entry.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 total, 15 paid places). `main.py` reads one snapshot of Roblox game
records and ranks the under-25k-visit games most likely to pass 100,000
visits within the following 30 days.

## How it works

A logistic regression (17 features, L2 = 1.0) fitted offline on the 12 public
practice weeks. The week kind is read off the snapshot itself — the median
last7/prev7 daily-visit ratio of established (≥25k visits) games — and a dead
week (ratio < 0.89) answers `[]`. Otherwise games with P(breakout) ≥ 0.10 are
emitted, likeliest first, capped by week kind (quiet 4 / normal 7 / viral 10).

Features per game: 14-day and 7-day log daily-visit slopes (computed over
days with visits only — pre-release zero days would inflate a young game's
slope ~10x), log last7/prev7 and last3/prev3 ratios (floored denominators,
capped at 10), momentum, elevation, log1p levels, a decayed 30-day
projection and its margin to the 100k bar, favorites share (clamped to 0.20),
session minutes, log age, a young-game flag, the week-kind proxy, spike
ratio, and the count of nonzero days. Inputs are standardised on the
practice pool and clipped to ±5σ.

## Results (reference checker, all 13 public examples)

| case | score | bar | | case | score | bar |
|---|---|---|---|---|---|---|
| ex1 | 1.0000 | 1.0 pass | | p07 | 0.6403 | 0.4 pass |
| p01 | 0.0000 | 0.4 fail | | p08 | 0.9306 | 0.4 pass |
| p02 | 0.3904 | 0.4 fail | | p09 | 0.8416 | 0.4 pass |
| p03 | 0.7654 | 0.4 pass | | p10 | 1.0000 | 0.4 pass |
| p04 | 0.4123 | 0.4 pass | | p11 | 1.0000 | 0.4 pass |
| p05 | 0.4935 | 0.4 pass | | p12 | 1.0000 | 0.4 pass |
| p06 | 0.5546 | 0.4 pass | | | | |

**11/13 pass, practice mean 0.6691.** Every case runs in 57–293 ms wall
(cap 2,000 ms) and two runs are byte-identical. p01 (both breakouts
near-invisible at snapshot) and p02 (one breakout missed, the other ranked
first) are the accepted failures.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/in MAKEFUN_OUTPUT_DIR=/path/to/out \
  python3 -P -s main.py
```

One `<id>.in` snapshot per run; the answer lands in `<id>.out` as
`{"ranked": ["g123", ...]}` (at most 10 ids, empty list allowed). Python
3.13 stdlib only — no third-party packages, no network. The program writes
only to `$MAKEFUN_OUTPUT_DIR`, never beside itself.

## Test it

Score one case against the kit's reference checker (from the kit directory):

```sh
node examples/reference/checker/pack/main.ts \
  examples/reference/p02.in examples/reference/p02.out /tmp/out/p02.out
```

## Files

- `main.py` — the entrypoint (stdlib only).
- `README.md` — this file.
- `LICENSE` — MIT.
