# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wsjwxd147-cmyk/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wsjwxd147-cmyk/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads one snapshot of Roblox game records and writes a
ranked shortlist (at most 10) of the games under 25,000 total visits most
likely to pass 100,000 visits within the following 30 days. Built for
make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty.

## How it works

`main.py` (Python 3.13, standard library only) gives every eligible game
a breakout probability from a logistic model fitted on the 12 public
practice snapshots:

- **Recent level** — the median of the last 3 nonzero daily visits
  (a median, not a mean, so a single spike day cannot carry a flat game).
- **Growth** — log-linear slopes over the last 7 and all 14 days, shrunk
  toward zero in proportion to how little history backs them: a slope
  fitted to two days of data is mostly day-to-day noise.
- **Staying power** — favorites share and average session length, the
  noisy signs of how long growth lasts.
- **Distance to the bar** — the log of the daily rate a game still needs
  to reach 100k, measured against its recent level.
- **Week context** — the drift of established games' daily visits says
  what kind of week it is: below ~0.98 nothing breaks out, so the answer
  is the empty list; a rising platform earns more picks (5 in a
  quiet/normal week, 10 in a viral week).

The output is deterministic: the same snapshot always yields the same
bytes.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

It reads every `*.in` file in the input directory and writes the matching
`*.out` file (`{"ranked": ["g123", ...]}`) to the output directory.
A single file can be passed directly: `python3 main.py snap.in out.out`.

## Local check

Against the kit's 13 public examples the entry passes 10 (76 of 100 dev
points): the brief example, 1 of 3 quiet weeks and 2 of 3 normal weeks
at the 0.4 bar, all 3 viral weeks, and all 3 no-breakout weeks by
answering the empty list.
Each case runs in ~0.07 s, far inside the 2 s cap.
