# Undervisited Radar — v3

[![make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Rank the Roblox games under 25,000 visits most likely to pass 100,000
visits within the next 30 days. Entry for the make.fun bounty
**[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)**
($500 total, 15 paid places).

## Method

A logistic regression (24 features, L2 = 1.0, fitted by IRLS on the 12
public practice weeks) scores every eligible game from its 14 daily
visit counts, favorites share, and session length:

- **Growth, visits-only:** 14-day and 7-day log slopes computed over
  days with visits only, so pre-release zero days do not inflate young
  games' slopes; last7/prev7 and last3/prev3 log growth ratios.
- **Sustained vs spike:** recency of the max day, fraction of nonzero
  last-7 days above the 14-day nonzero median, last-3 vs mid-7 momentum,
  favorites-share × growth and session × growth corroboration, max-day
  share and coefficient of variation of the last 7 days.
- **Projection, fixed in v3:** the decayed 30-day projection compounds
  a slope that is first shrunk by the nonzero-day count
  (`s * nnz/(nnz+2)`) and clipped at 0.15, so a young game whose 2–3
  nonzero days happen to rise no longer projects ~40× one whose days
  fall. The projection margin against the 100,000-visit bar is a feature.
- **Week kind from the snapshot itself:** median last7/prev7 ratio of
  established (≥ 25k visits) games. A week is quiet / normal / viral at
  0.99 / 1.10, with emission caps of 4 / 7 / 10 picks.
- **No-breakout gate, doubled in v3:** emit an empty list when the
  established-median drift is below 0.89 **or** the all-games median
  drift is below 0.915. Blind round 2 scored 84 — 14 of 15 breakout
  weeks passed but 0 of 2 no-breakout weeks — so the second, partly
  independent read of the same week drift is the highest-leverage fix.

Emission: probability ≥ 0.08, at most the week-kind cap, likeliest first.

## Results (public examples, reference checker)

| case | score | case | score |
|------|-------|------|-------|
| ex1  | 1.0000 | p07 | 0.7105 |
| p01  | 0.0000 | p08 | 0.9216 |
| p02  | 0.2463 | p09 | 0.9364 |
| p03  | 0.7654 | p10 | 1.0000 |
| p04  | 0.5187 | p11 | 1.0000 |
| p05  | 0.5462 | p12 | 1.0000 |
| p06  | 0.6774 | | |

11/13 pass at bar 0.4, mean 0.7171. Leave-one-week-out cross-validation
(fit on 11 weeks, score the held-out week): mean 0.6540, 10/12 pass at
bar 0.4 — up from the v2-equivalent's 0.6241 / 8/12. The two failing
practice cases are structural: their missing breakouts are flat at the
snapshot and start rising only in the 30 days after it, which nothing in
the snapshot shows.

## How to run

```sh
# one snapshot (the grader runs: python3 -P -s main.py, 2 s per test)
mkdir -p /tmp/radar-in /tmp/radar-out
cp <kit>/examples/reference/p07.in /tmp/radar-in/p07.in
MAKEFUN_INPUT_DIR=/tmp/radar-in MAKEFUN_OUTPUT_DIR=/tmp/radar-out \
  python3 -P -s main.py
cat /tmp/radar-out/p07.out
```

Score it with the kit's reference checker:

```sh
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/reference/p07.in <kit>/examples/reference/p07.out \
  /tmp/radar-out/p07.out
```

## How to test

- All 13 public examples replay at 11/13 (see table above); every case
  runs in well under the 2-second cap including interpreter start.
- Edge cases (empty games, malformed JSON, no eligible games, empty
  daily visits) all exit 0 with a valid `{"ranked": [...]}` answer.
- Two runs over the same input are byte-identical.
- Stdlib only (`json`, `math`, `os`, `statistics`); no network, no
  writes outside `$MAKEFUN_OUTPUT_DIR`.

## Files

- `main.py` — the entrypoint (stdlib only, Python 3.13 in the grader).
- `README.md` — this file.
- `LICENSE` — MIT.
