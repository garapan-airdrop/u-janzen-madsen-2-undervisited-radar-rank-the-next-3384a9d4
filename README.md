# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=jjqnkn84)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/garapan-airdrop/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=jjqnkn84)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/garapan-airdrop/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=jjqnkn84)

Entry for the [Undervisited Radar](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=jjqnkn84) bounty on make.fun: given a snapshot of Roblox games (each with 14 days of daily visits), rank the under-25,000-visit titles most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.ts` is a single self-contained Node.js program (standard library only, no network, no randomness — the same input always produces the same bytes). For every eligible game it derives 18 features from the daily series — log-linear trend and its significance, residual spread, last-day lift against trend, recent-vs-early growth, favorite rate, session length, age, distance to 100k, zero days, spike ratio, late-window slope, and the share of up days — then scores the game with two small models fitted on the kit's 12 practice snapshots:

- a logistic regression for P(breakout), and
- a ridge regression for log(visits 30 days out), mapped to a probability with a sigmoid centred on log(100k).

The two probabilities are averaged, recalibrated once with Platt scaling, and used both to rank and to size the answer. A three-signal "nothing week" gate (weak best candidate, few growing games, flat median trend — all three at once) answers with an empty list when the snapshot looks dead; otherwise every game clearing a 0.20 calibrated probability is listed, best first, at most ten.

## Local validation

Leave-one-snapshot-out over the 12 practice snapshots: 10 of 12 clear the 0.4 bar (the two misses are the quiet weeks, where only two games break out). The brief's example answers exactly `["g114"]`. Two runs over the same inputs are byte-identical.

Run locally:

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Or grade it the way the server does:

```sh
node cli/makefun.mjs grade-local --driver process --worktree
```

## License

MIT — see [LICENSE](LICENSE).
