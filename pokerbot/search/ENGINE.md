# The engine search: a CPU-only bot

A second real-time search next to `SearchAgent` (see [`README.md`](README.md)).
It runs in the Rust engine, needs no GPU and no neural nets, and plays on top
of a tabular blueprint from the range solver
([`../blueprint/mccfr/README.md`](../blueprint/mccfr/README.md)).

| Blueprint | Agent | `search.backend` |
|---|---|---|
| `search:blueprint:<strategy file>` | `EngineSearchAgent`, described here | `engine`, the default for these; `torch` selects `SearchAgent` |
| `search:neural:<run dir>`, others | `SearchAgent` | `torch` |

The production bot (`configs/match_search_vn.yaml`) uses `SearchAgent` and is not
affected. **The two bots have not played each other yet**, so nothing here says
which is stronger. On a machine that has both, this settles it:

```bash
python scripts/match_two_bots.py --hands 40    # a trial: do both bots run?
python scripts/match_two_bots.py               # 4,000 hands, roughly 10 hours
```

Both bots get the production bot's thinking time per street. Deals are played
twice with the seats swapped, card luck is taken out, and the number of hands is
fixed in advance. Ctrl+C stops the match and the same command continues it.

From nothing to a playing bot, on the CPU:

```bash
python scripts/build_buckets.py --config configs/buckets_500.yaml     # 1.5 minutes on 4 cores
python scripts/train_mccfr.py --config configs/mccfr_range.yaml       # one hour
python scripts/play_match.py --a human --b search:blueprint:runs/mccfr_range/strategy.bin --hands 50 --seed 1
```

```bash
python scripts/play_match.py --a search:blueprint:runs/mccfr_range/strategy.bin --b equity --hands 200 --duplicate
```

## How it works

`engine/src/subgame.rs` runs the traversal of the blueprint trainer
(`engine/src/range_cfr.rs`) on the rest of the current hand: the betting tree
from the start of the current street, with the real pot, stacks and board, and
a range for each player.

- **No depth limit and no rollouts.** The solve always goes to the showdown.
- **Exact hands on the current street.** Each of the 1,326 hands has its own
  strategy where the decision is made. Later streets use the blueprint's card
  buckets, and will be solved exactly when they are reached.
- **Warm start.** On the flop and turn the solve starts from the blueprint's
  strategy, which counts for as much as 10,000 iterations, and improves on it.
- **The river is exact.** There are no cards to come, so nothing is sampled:
  regret matching+ over the whole tree converges to an equilibrium.
- **Ranges.** Before the flop they come from the blueprint. After a street,
  each player's range is multiplied by the solved probability of what they did.
  Our own part uses the strategy we really played.
- **Odd bet sizes.** A bet the abstraction does not have becomes a branch of
  the tree at its real size, warm-started from the nearest size the blueprint
  knows. If that happens after we have acted on the street, the tree is rebuilt.
- **The line that was played** gets special care. At least half of the samples
  follow it, our own strategy on it stays as it was played, and the opponent
  takes the observed action with at least 2% of every hand. Without this, a
  solution that never makes the observed bet has no trained answer to it: the
  first version of this agent answered unknown bet sizes at random and lost
  2,400 mbb/h to the `equity` bot.
- **Hidden cards.** The searcher solves for our whole range and never sees the
  hand we hold. The agent picks that hand's row from the answer.

There is no safe-resolving gadget here. Ranges are fixed at the start of each
street, as in Pluribus, with 2% uniform mixed in (`range_mix`) so that no hand
is ruled out completely.

## Measured

All on the 4-core development container (no GPU), with 95% intervals.

### On the one-hour blueprint

This is the finished bot: `mccfr_range.yaml` trained for its full hour.

| Real matches, 10,000 duplicate hands each | Search | Blueprint alone, same deals |
|---|---|---|
| `equity` | +516 ± 292 mbb/h | +355 ± 263 |
| `mccfr_small.yaml` blueprint, which bets other sizes | +501 ± 255 | +345 ± 245 |

The matches used only 0.15 s per flop decision and 0.1 s after it, on one
thread. They show that the bot works, but are too noisy to size the gain. The
low-noise measurement described below, at 1.0 / 0.5 / 0.3 s per decision, does:

| Opponent | Total, mbb/hand | flop | turn | river |
|---|---|---|---|---|
| blueprint | +160 ± 53 | +12 ± 6 | +59 ± 31 | +89 ± 32 |
| folder | +146 ± 53 | +14 ± 6 | +49 ± 28 | +83 ± 43 |
| caller | +140 ± 64 | +1 ± 6 | +58 ± 33 | +81 ± 39 |
| raiser | +180 ± 64 | +17 ± 11 | +60 ± 35 | +103 ± 41 |

In river spots a best response wins 71 mbb from the search and 3,530 mbb from
the blueprint; in turn spots 1,768 and 3,784 mbb (1 s per decision).

### On a 12-minute blueprint

The tuning was done here.

**Real matches** (`play_match.py`, duplicate), at only 0.15 s per flop decision
and 0.1 s after it, on one thread:

| Opponent | Search | Blueprint alone |
|---|---|---|
| `equity` (8,000 hands) | +690 ± 325 mbb/h | +405 ± 312 on the same deals |
| `mccfr_small.yaml` blueprint, which bets other sizes (5,000 hands) | +502 ± 350 | +372 ± 40 (400,000 other hands) |
| `always_call` (5,000 hands) | +3,318 ± 570 | +2,049 ± 404 (6,000 other hands) |

**Over whole hands** (`engine/examples/search_match.rs`): what searching every
street gains over playing the blueprint, at 1.0 / 0.5 / 0.3 s per decision on
the flop / turn / river.

| Opponent | Total, mbb/hand | flop | turn | river |
|---|---|---|---|---|
| blueprint | +211 ± 82 | +26 ± 13 | +91 ± 39 | +95 ± 39 |
| folder | +201 ± 78 | +20 ± 11 | +78 ± 35 | +103 ± 43 |
| caller | +180 ± 82 | +15 ± 10 | +75 ± 38 | +91 ± 45 |
| raiser | +224 ± 91 | +38 ± 22 | +106 ± 47 | +80 ± 38 |

This measurement plays whole ranges and scores each street's solution on its
own, which removes nearly all card luck; the streets add up to the total. The
folder, caller and raiser are the blueprint with one kind of action made ten
times as likely. They are there because the blueprint alone is a poor judge: a
solution can beat it by exploiting its habits. Note what this does not cover:
every hand stays on the betting tree and each street is solved once, at its
start. **Always confirm a change with real matches against bots that bet other
sizes.**

**At the default budgets**, per spot reached in blueprint self-play
(`engine/examples/search_gain.rs`):

| Street | Seconds | Iterations | Gain per spot | A best response wins, from the blueprint | from the search |
|---|---|---|---|---|---|
| flop | 2.0 | 3,900 | +38 ± 18 mbb | | |
| turn | 1.0 | 5,600 | +97 ± 62 mbb | 3,099 mbb | 1,483 mbb |
| river | 1.0 | 510 | +291 ± 60 mbb | 3,295 mbb | 71 mbb |

The turn's best response also attacks the solution's rough plan for the river,
which real play replaces by a river solve.

**Speed.** In real matches at the default budgets the slowest decisions took
2.00, 1.00 and 1.01 s. The torch search needs 25 s for one flop decision with one
iteration. The agent takes about 10 s to load; a match against the blueprint
needs 2.7 GB of RAM for both.

**Warm start.** Gain per spot, and what a best response wins on the turn, by
the number of iterations the blueprint counts for:

| Warm start | Turn, 0.25 s | Turn, 0.5 s: best response | Flop, 1 s |
|---|---|---|---|
| 0 | -61 ± 63 | 2,894 mbb | |
| 1,000 | +34 ± 57 | 2,821 mbb | |
| 3,000 | +87 ± 43 | 2,234 mbb | -16 ± 23 |
| 10,000 | +87 ± 40 | 2,219 mbb | +26 ± 14 |
| 30,000 | +43 ± 33 | | +17 ± 8 |

On the river a warm start does harm: the solution stays as exploitable as the
blueprint, although its gain against the blueprint looks fine.

## Limits

- A better blueprint leaves less to gain: about 210 mbb/hand after 12 minutes of
  training, 160 after an hour.
- Re-solving from fixed ranges carries no guarantee against an opponent who
  exploits it by steering into spots the ranges get wrong.
- Too little time is worse than none: at 0.02 s per decision the river search
  lost 344 ± 137 mbb per spot to the blueprint. From 0.1 s it gains. The real
  matches above are the shortest flop and turn budgets tried.
- Heads-up only, like the blueprint.
