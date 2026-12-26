# Poker bot: faster training, run on the home PC

Written 2026-12-26 against `main` (46029d4). It builds on [`roadmap.md`](roadmap.md): the goals and gates there stand. This replaces its order of work and its compute plan (sections 11 and 14), with everything run on the home PC (RTX 4070 Ti, i9-13900K, 64 GB RAM).

## Bottom line

- **The remaining heads-up work is about 840 GPU-hours at today's speed.** The speed work below should bring that to about 400. At 10 hours a night that is 12 weeks down to 6.
- **Most of that time is testing the bot, not training it.** Net training is only 3 to 4 hours per round. Test matches are the biggest cost, and they spend 72% of their time on flop decisions.
- **So the first job is a faster flop solver.** It speeds up test matches, preflop training and the bot's own play at once.
- **Then train for 200bb stacks.** Both public bot benchmarks play only 200bb, and every net so far has only seen 100bb.

## Where things stand

| | GPU bot | CPU bot |
|---|---|---|
| How it plays | Solved preflop table, then GPU search with neural nets | One-hour strategy table, then search on the CPU |
| Training so far | Four rounds on the 4070 Ti, October 2026 | One hour in the cloud, December 2026 |
| Stack depth | 100bb only | 100bb only |
| Tested against | Its own earlier versions, scripted opponents | Simple bots |

- **They have never played each other.**
- **The GPU bot's trained files are not on GitHub.** Git ignores `runs/`, `data/` and `*.pt`, so the PC may hold the only full copy.
- **The October test runs may be unfinished.** The roadmap last recorded them a quarter done.

## Where the GPU hours go

"Today" comes from speeds recorded in the repo. "Target" assumes the speed work in step 2 succeeds, so treat it as a goal until the PC confirms it.

| Job | Today (h) | Target (h) | What changes |
|---|---:|---:|---|
| 11 scripted opponents, 20,000 hands each | 165 | 55 | Faster flop, early stopping |
| Exploit test (LBR), 6 setups | 108 | 64 | Faster flop |
| 100,000-hand reliability run | 75 | 2 | Count the test hands above instead |
| 200bb nets, first round | 47 | 35 | Better river solves, faster flop |
| 200bb preflop table | 18 | 14 | Faster flop |
| Preflop tables for 11 more depths | 198 | 60 | Start each depth from its neighbor |
| Slumbot, 20,000 hands | 20 | 13 | Faster flop |
| GTO Wizard Benchmark, 100,000 hands | 100 | 64 | Faster flop |
| Large data round, 10M river samples | 110 | 85 | Better river solves |
| **Total** | **841** | **392** | |

The least certain rows are the scripted opponents (early stopping saves 40% of the hands if October's averages hold), the 200bb round (deeper trees cost more) and the preflop depths (2.5 is untested).

## Step 0: Get the PC ready

1. **Back up `runs/` and `data/abstraction/`** to another drive before anything else.
2. **Check AWS for leftovers.** `python cloud/aws/fleet.py --job archetypes lbr soak --status` shows any machines still running and what October's tests finished. Stop anything still up, and keep the results.
3. **Pull `main`, rebuild the Rust engine and run the tests,** including the GPU ones. The December merge was never tested on a graphics card.
4. **Make `main` the default branch on GitHub.** The current default is an old copy, and it has already misled one session.
5. **Record baseline speeds** and commit them, so every later speedup is compared with this PC.

**Done when** the PC reproduces October's numbers within 10%: about 40 river samples/s, and about 58 flop iterations in 4 seconds.

## Step 1: Play the two bots against each other

`scripts/match_two_bots.py` does this: 4,000 duplicate hands, about 10 hours. A match that size resolves differences of roughly 270 mbb/hand.

```bash
python scripts/match_two_bots.py --hands 40   # trial, 5 to 10 minutes
python scripts/match_two_bots.py              # the full match; rerun to continue
```

- **GPU bot wins, or it is too close to call:** continue as below. It is the bot that gains from GPU training.
- **CPU bot clearly wins:** stop and find out why before spending 400 hours on the other one.

## Step 2: Speed work

In order of payoff. Each change must give the same answers as the old code in tests and show its speedup on the PC. Otherwise it is dropped.

**Status, 2026-12-26.** Written and tested on a CPU. No GPU has run any of it, so the first job on the PC is `python scripts/bench_speed.py`, which times the new code against the old solver in about 3 minutes.

| | State | Measured on one CPU core |
|---|---|---|
| 2.1 Flop solver | done | 2.9 s to 0.8 s per iteration on the production tree, without the net |
| Preflop class values (new) | done | 499 s to 1.8 s per flop solve |
| 2.2 Fewer GPU-hours for tests | early stopping done: `run_archetypes.py --stop-early`; counting reliability hands not started; several tables at once dropped, see "Not worth doing" | 108,000 hands instead of 180,000 in simulation |
| 2.3 River accuracy | done, opt-in: `--tolerance 0.0015 --iterations 1500` | labels within 0.003 to 0.005 of the pot at every stack depth |
| 2.4 Data size, loading, resuming | done, except reading shards from disk | needs the GPU |
| 2.5 Preflop from a neighbor | not started | |

**Preflop class values** were not in this plan. After each flop solve, `solve_preflop.py` ran 338 passes through the tree to learn what every hand is worth against each of the 169 starting-hand classes. One matrix product per group of hand endings now gives all of it. The flop iterations account for about 10 of the 18 hours of the last preflop solve, and this step for much of the rest.

### 2.1 Rewrite the flop solver (target: 2x)

- **Evidence:** the river solver was already rewritten to a compact layout, and handles about 2,640 tree nodes per millisecond. The flop solver handles about 310.
- **Cause:** the flop solver pads every decision to the widest menu. On the production tree its tables are 4.5x larger than needed. It also recomputes both players' ranges when only one changed.
- **Check so far:** on one river tree, on a CPU, the compact version ran 3.2x faster with matching results. About a fifth of flop time is the neural net, which this does not touch, so 2.2x is a realistic ceiling.
- **Work:** move `RangeSolver` to the layout in `batch_solver.py`, and add chance cards, net leaves, locked nodes and the safety gadget.

### 2.2 Test with fewer GPU-hours

- **Stop once the verdict is clear.** The rule is fixed before the first hand, and its checks are strict enough that stopping early makes no more mistakes than playing on. Opponents end early on clear failures and clear passes.
- **The bot may win at most 100 mbb/hand less than the blueprint.** The old rule, "not significantly less", already drew the line at 90 to 100 against ordinary opponents. At 100, a bot as good as the blueprint passes 98% of the time, and one that is 200 behind passes 2% of the time. At 50, good bots would fail 15% of the time. At 150, bots 200 behind would pass 14% of the time.
- **Count test hands toward the reliability run** by logging crashes, fallbacks and decision times in every match.

### 2.3 Solve river spots to an accuracy, not a fixed count

All river training data uses the same 300 or 400 iterations. I compared 300 iterations with near-exact solves:

| Pot | Stacks behind ÷ pot | Label error (share of pot) |
|---:|---:|---:|
| 4 bb | 24.5 | 0.044 |
| 5 bb | 19.5 | 0.007 |
| 8 bb | 12.0 | 0.005 |
| 12 bb | 7.8 | 0.003 |
| 20 bb | 4.5 | 0.004 |
| 50 bb | 1.5 | 0.002 |
| 100 bb | 0.5 | under 0.001 |

- **Small pots with deep stacks are under-solved.** There the label error is as large as the net's own error, about 0.03. This will matter more at 200bb.
- **Large pots are over-solved.** 75 to 100 iterations would be enough.
- **Change:** set iterations by stack-to-pot ratio, and floor regrets at zero. The floor gave 19% lower exploitability at 300 iterations and was better in 15 of 16 spots.
- **Built as:** each batch runs until its mean exploitability is 0.15% of the pot. That takes about 100 iterations for large pots and 600 for small ones. It is a quality gain at about today's speed, not a speedup. A looser `--tolerance 0.003` would be faster.
- **Caveat:** the table has two spots per row and used synthetic ranges. Repeat it on the PC with a few hundred real ones.

### 2.4 Remove the data-size limit

- **Memory:** the loader held two copies of the data, so 64 GB ran out at about 3M samples. Today's set is 1.4M. It now holds one, which doubles the limit to about 6M. Step 6's 10M samples still need shards read from disk.
- **Speed:** training steps for the same river net took about 6 ms with data on the GPU and 20 ms from system memory. The next batches now load in the background (`--prefetch`).
- **Interruptions:** training saves its state every 10 minutes, and the same command with `--resume` continues it. A resumed run ends in the same net as one that was never stopped.

### 2.5 Start each preflop table from a neighbor

Today's solve runs 16 rounds from a weak starting point. Starting the 80bb table from the 100bb one should take far fewer. Prove it on one depth first.

### Not worth doing

- **Another Deep CFR blueprint.** It takes about 20 hours, and the last one did not beat the one before it.
- **Fewer iterations everywhere.** Halving them roughly doubles the label error.
- **The newest published solver schedule (HS-DCFR).** On 16 river spots it matched the simple floor in 2.3 at 150 iterations and was worse at 100.
- **Several GPU programs at once on Windows.** They take turns on the card instead of sharing it.
- **Several tables at once in one program.** This plan first expected 4x on turn and river solves. The timings in `value_net_eval.md` say otherwise:
  - The net costs about 1 ms per 1,000 rows on the 4070 Ti, whether a call has 1,440 rows or 68,000. Bigger batches do not make it cheaper.
  - It takes about 5.4 of the 6.3 ms of a turn iteration, so turn solves would gain 1.2x at best. Flop solves already fill the GPU.
  - River solves would gain about 4x, but they are 6% of match time (11% once the flop is faster).
  - In all, matches would run 1.1 to 1.15x faster. Stopping river solves once they are accurate enough saves about half of that with far less code.

## Step 3: Finish the 100bb tests

1. Run what is left of the scripted opponents and the exploit test.
2. Build the exploitation layer (roadmap 1.6). The bot currently breaks even against a calling station that its own blueprint beats by 2.7 bb/hand, so Gate 1 fails without it.
3. Play a first session of 300 to 500 hands against you.

**Done when** roadmap Gate 1 passes.

## Step 4: Train for 200bb

This is the first big new training run, and nearly all of it is on your GPU.

1. **Blueprint, on the CPU.** Train a 200bb strategy table with the new range solver. At 100bb that takes an hour on 4 cores. It fills a gap in the roadmap, which has no 200bb blueprint, and supplies realistic training hands.
2. **River data:** 3M samples with stacks from 10 to 250bb, solved as in 2.3.
3. **Nets:** the river net, then the turn net from its labels.
4. **One round on the bot's own play:** record the spots its search reaches, solve them, retrain. These rounds gave some of the best gains so far.
5. **Preflop:** a 200bb table.
6. **Outside opponents:** Slumbot first, then the GTO Wizard Benchmark, which needs an API key you request.

**Done when** the 200bb exploitability on the fixed test spots is within 25% of 100bb, and both outside scores are on record.

## Step 5: Other stack depths

Do 20bb and 50bb first, since Gate 3a needs only those plus 100 and 200. Fill in the rest if the results between them are poor. The nets from step 4 already cover these depths.

## Step 6: One large data round

- **Size:** 10M river samples, seven times today's. That is 106 GB on disk.
- **Limit:** 50M samples, the size used by the closest published bot (Supremus), is 530 GB in today's format. October's notes list about 520 GB free.
- **Go further only if this round clearly lowers exploitability.** An earlier fourfold increase cut net error by only 11%, so more data alone may not pay.

Six-player tables stay in the roadmap after this. Their training runs on the CPU, and the full version needs more memory than this PC has.

## Running it at home

- **One queue, one GPU job at a time.** Extend `cloud/aws/fleet.py`, which already queues, resumes and keeps Windows awake. It needs a local-only mode, plus data, net and preflop jobs.
- **Put CPU work alongside.** Blueprints and scripted-opponent baselines can run while the GPU trains.
- **Pause for games or play sessions.** Every job must stop cleanly and resume. The exploit test cannot yet, so keep its blocks short.
- **Watch video memory.** Two past slowdowns came from filling the 12 GB. Have the queue log memory and speed, and stop if speed halves.
- **Power:** the PC should draw about 0.4 kW while training. At $0.17/kWh, 400 hours is about $27.
- **Let Claude run it.** Start Claude Code in the `poker-bot` folder on the PC with Remote Control on. You can then follow and steer from your phone.

## Decisions for you

1. **How many hours a night can the PC run?** At 10 hours, 400 GPU-hours is about 6 weeks. At 20 hours it is under 3.
2. **Is AWS off the table?** This plan assumes so. It would shorten the test runs, at about $0.50 per GPU-hour.

## How the numbers were made

- **From the repo:** `docs/value_net_eval.md`, `docs/preflop_eval.md`, `pokerbot/eval/README.md` and `docs/roadmap.md`.
- **Measured for this plan, in the cloud on a CPU:** the padding on the 18,294-node production flop tree, the 3.2x solver comparison, the solver variants on 16 river spots, and the label errors on 14 spots.
- **Not measured:** anything on your GPU. Every "target" needs step 0's baseline and a rerun on the PC.
- **HS-DCFR paper:** [Zhang, McAleer and Sandholm, arXiv 2404.09097](https://arxiv.org/abs/2404.09097).
