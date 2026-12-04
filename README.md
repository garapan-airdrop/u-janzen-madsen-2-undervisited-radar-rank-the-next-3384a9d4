# Undervisited Radar — Rank the Next Roblox Breakout

![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/garapan-airdrop/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/garapan-airdrop/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)

Entry for the [Undervisited Radar](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=jjqnkn84) bounty ($500): an offline program that reads one snapshot of Roblox game records and writes a ranked shortlist of the new titles under 25,000 visits most likely to pass 100,000 visits within the following 30 days.

## How to run

```sh
node main.ts
```

The program reads the snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` (default
`/input`) and writes `{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR/<id>.out`
(default `/output`). It also accepts explicit paths:
`node main.ts <input> <output>`. Node.js 22, standard library only, no
network access, deterministic — the same input always produces the same bytes,
well inside the 2-second cap (~0.2 s per case).

## Model

Each eligible game (under 25,000 visits) is described by 18 features of its
14-day visit history: total visits, favorite rate, session length, age,
half-to-half and 3-day log growth, last-day and biggest-day shares, spike
ratio, trend slope, acceleration, zero-day share, second-half share, recent
volume levels, stability, and recent volume relative to the week's median
eligible game. The features are standardized (clipped to ±4σ), then:

1. A ridge regression predicts log future 30-day visits.
2. That prediction is appended as a 19th feature and a logistic regression
   (fitted by IRLS) turns the 19 features into a breakout probability.
3. Games are ranked by that probability, likeliest first, at most 10 picks.

All coefficients were fitted on the 12 public practice snapshots shipped with
the kit (leave-one-snapshot-out: 10 of 12 pass the 0.4 bar; the three
nothing-broke-out weeks are caught by the platform-growth gate, which returns
an empty list).

## Local grade

`grade-local --driver process --worktree` on the kit (level 97):
**84/100**, 11 of 13 cases pass, 0 failed runs, deterministic (L1 regrade
reproduced byte for byte):

| case | score | note |
|---|---|---|
| ex1 | 4/4 | single eligible game, ranked first |
| p01 | 0/8 | known hard week (late risers the history cannot see) |
| p02 | 0/8 | known hard week |
| p03–p09 | 8/8 each | breakout weeks |
| p10–p12 | 8/8 each | nothing weeks, caught by the gate |

Verify locally with the kit's CLI:

```sh
node cli/makefun.mjs grade-local --kit . --bot <path-to-this-repo> --driver process --worktree
```

## Files

- `main.ts` — the whole program (entrypoint).
- `LICENSE` — MIT.
