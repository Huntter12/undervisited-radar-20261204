# Undervisited Radar v2

[![make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![live entry](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/live.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads one snapshot of Roblox game records and ranks the
under-25,000-visit titles most likely to pass 100,000 visits within the next
30 days — the likeliest first, at most 10 picks.

## How it works

A logistic regression over 24 features, fitted on the 12 public practice
weeks (2,325 eligible games, 68 breakouts). The base features capture
growth slopes (14-day and 7-day, computed over days with visits only, so a
new launch's pre-release zeros cannot fake a slope), recent-vs-previous-week
and last-3-days momentum, elevation above the 14-day mean, the current daily
level, and a decayed 30-day projection of the last-3 daily rate toward the
100,000-visit bar — plus favorites share, session length, age, and the week
kind itself.

Version 2 adds sustained-vs-spike discrimination, the failure mode the
blind round 1 result exposed (rank 5,019 / 6,338): the previous model could
not tell a one-day viral spike from a steady climber. Five new features
measure it directly:

- **recency of the week's max day** — a climber's best day is yesterday; a
  spike's best day is already days old (59% of practice breakouts peak on
  the most recent day, vs 23% of non-breakouts);
- **consistency** — the share of nonzero last-7 days above the 14-day
  nonzero median (strongest for established games);
- **late-week momentum** — last 3 days vs the 4 days before them inside the
  last week;
- **corroboration** — favorites share and session length multiplied by
  positive growth: a real breakout's favorites and session time rise with
  its visits; a spike's do not (the strongest single discriminators in the
  practice data, and decisive for one-day launches).

The week kind comes from the snapshot itself: the median last7/prev7
daily-visit ratio of established (≥25,000 visits) games. Below 0.89 the
platform is in a no-breakout week and the answer is empty. Otherwise the
model emits games with breakout probability ≥ 0.08, capped at 4 / 7 / 10
picks for quiet / normal / viral weeks.

## Validation

Reference-checker replay over all 13 public examples (bar 1.0 for ex1,
0.4 for the practice weeks) — see the run log for the per-case table.
Every case runs in well under the 2 s cap including interpreter start, two
runs are byte-identical, and malformed or empty input exits 0 with an empty
list.

## How to run

```sh
mkdir -p /tmp/radar-in /tmp/radar-out
cp <snapshot>.in /tmp/radar-in/
MAKEFUN_INPUT_DIR=/tmp/radar-in MAKEFUN_OUTPUT_DIR=/tmp/radar-out \
  python3 -P -s main.py
cat /tmp/radar-out/<snapshot>.out
```

## How to test

Score one answer with the kit's reference checker (from the unpacked kit):

```sh
node examples/reference/checker/pack/main.ts \
  examples/reference/p01.in examples/reference/p01.out \
  /tmp/radar-out/p01.out
```

## License

MIT — see [LICENSE](LICENSE).
