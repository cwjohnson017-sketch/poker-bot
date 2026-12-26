#!/usr/bin/env python
"""The production bot against the CPU-only bot, on this machine.

    python scripts/match_two_bots.py              # 4,000 hands, about a night
    python scripts/match_two_bots.py --hands 40   # a short trial, 5 to 10 minutes

The neural bot is ``match.a`` of ``--config`` with that file's settings (the
production bot of configs/match_search_vn.yaml, on the GPU). The CPU-only bot
(pokerbot/search/ENGINE.md) is ``--cpu-bot``, by default the first of
runs/trained-bot/strategy.bin and runs/mccfr_range/strategy.bin that exists. It
gets the same thinking time per street as the neural bot. The bots take turns,
so they do not compete for the machine.

Fair and repeatable: every deal is played twice with the seats swapped, card
luck is taken out of the results (pokerbot/eval/luck.py), and the number of
hands is fixed before the first one (docs/roadmap.md, section 10). The verdict
comes only at the end. Numbers shown on the way are not one.

Ctrl+C stops the match. The same command continues it: finished chunks are kept
in ``--out``. Everything per decision (time, iterations, fallbacks) is there too.

Paths are relative to the project folder, wherever the script is started from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from match_search import log, play_chunk, save, summarise  # noqa: E402

from pokerbot.agents import make_agent  # noqa: E402
from pokerbot.config import REPO_ROOT, game_config, git_hash, load_yaml  # noqa: E402
from pokerbot.engine_select import get_engine  # noqa: E402
from pokerbot.eval.stats import win_rate  # noqa: E402
from pokerbot.search import search_config  # noqa: E402

CPU_BOTS = ("runs/trained-bot/strategy.bin", "runs/mccfr_range/strategy.bin")
STREETS = {1: "flop", 2: "turn", 3: "river"}


def find_cpu_bot(given: str | None) -> str | None:
    """The CPU-only bot's strategy file: ``given``, else the first default there is."""
    if given:
        return given
    return next((p for p in CPU_BOTS if Path(p).exists()), None)


def problems(spec: str, params: dict[str, Any], cpu_bot: str | None) -> list[str]:
    """What is missing for the match, in words. Empty when it can start."""
    import torch

    out: list[str] = []
    try:
        import poker_engine as pe

        ready = hasattr(pe, "Searcher")
    except ImportError:
        ready = False
    if not ready:
        out.append(
            "The Rust engine is missing or older than the code. Build it: "
            "cd engine, maturin develop --release, cd .."
        )
    if cpu_bot is None:
        out.append(
            "No CPU-only bot. Unzip trained-bot.zip into runs/ so that "
            f"{CPU_BOTS[0]} exists, train one (pokerbot/search/ENGINE.md), or name it "
            "with --cpu-bot."
        )
    elif not Path(cpu_bot).exists():
        out.append(f"The CPU-only bot {cpu_bot} does not exist.")

    prefix, _, path = spec.partition(":")
    if prefix == "search":
        cfg = search_config(params.get("config"))
        nets = [cfg.leaf.net, cfg.leaf.turn_net] if cfg.leaf.mode == "value_net" else []
        out += [
            f"The neural bot's value net {n} does not exist."
            for n in nets
            if n and not Path(n).exists()
        ]
        prefix, _, path = path.partition(":")
    if prefix == "preflop":
        if Path(path).exists():
            from pokerbot.search.preflop_solve import local_base

            base = local_base(torch.load(path)["base"])
            prefix, _, path = base.partition(":")
        else:
            out.append(f"The neural bot's preflop table {path} does not exist.")
    if prefix == "neural" and not Path(path.partition(",")[0]).exists():
        out.append(f"The neural bot's blueprint {path} does not exist.")
    if (params.get("blueprint") or {}).get("device") == "cuda" and not torch.cuda.is_available():
        out.append(
            "The neural bot needs the graphics card, and this PyTorch cannot use one. "
            "Run the match in the environment you use for the production bot."
        )
    return out


def verdict(lo: float, hi: float, mean: float, hands: int) -> str:
    """The result in words, from the neural bot's side (mbb/hand, 95% interval)."""
    if lo > 0 or hi < 0:
        winner, sign = ("NEURAL BOT", 1) if lo > 0 else ("CPU-ONLY BOT", -1)
        a, b = sorted((sign * lo, sign * hi))
        return (
            f"The {winner} is stronger in this match-up: it wins {sign * mean:.0f} mbb/hand, "
            f"with 95% confidence between {a:.0f} and {b:.0f}."
        )
    return (
        f"Not decided. After {hands:,} hands the neural bot's result is {mean:+.0f} mbb/hand, but "
        f"anything from {lo:+.0f} to {hi:+.0f} fits the data: the bots are too close for this "
        "many hands. Four times the hands halve that range. For that start a new match with "
        f"other cards: --hands {4 * hands} --seed 100000 --out runs/two_bots/longer.json"
    )


def keep_awake() -> None:
    """Ask Windows not to sleep while this program runs."""
    if sys.platform == "win32":
        import ctypes

        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", default="configs/match_search_vn.yaml", help="the neural bot's match YAML"
    )
    ap.add_argument("--cpu-bot", help="strategy.bin of the CPU-only bot")
    ap.add_argument("--hands", type=int, default=4000, help="fixed before the first hand")
    ap.add_argument("--chunk", type=int, default=50, help="hands between two saves")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/two_bots/match.json")
    args = ap.parse_args(argv)
    if args.hands < 4 or args.chunk < 2:
        ap.error("--hands must be at least 4 and --chunk at least 2")
    deals, per_chunk = (args.hands + 1) // 2, args.chunk // 2

    cfg = load_yaml(args.config)
    spec = str(cfg["match"]["a"])
    params = dict((cfg.get("agents") or {}).get(spec.partition(":")[0]) or {})
    cpu_bot = find_cpu_bot(args.cpu_bot)
    if wrong := problems(spec, params, cpu_bot):
        print("The match cannot start yet:", file=sys.stderr)
        for w in wrong:
            print(f"  - {w}", file=sys.stderr)
        print(f"(Looked in {Path.cwd()}.)", file=sys.stderr)
        return 2

    settings = {
        "neural_bot": spec,
        "cpu_bot": cpu_bot,
        "config": args.config,
        "deals": deals,
        "chunk_deals": per_chunk,
        "seed": args.seed,
    }
    out = Path(args.out)
    if out.exists():
        data = json.loads(out.read_text())
        if data.get("settings") != settings:
            print(
                f"{out} holds a match with other settings:\n  {data.get('settings')}\n"
                f"This one would be:\n  {settings}\n"
                "Repeat that command to continue it, or give this match its own --out.",
                file=sys.stderr,
            )
            return 2
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        data = {"settings": settings, "git": git_hash(), "chunks": []}
    done, chunks = len(data["chunks"]), -(-deals // per_chunk)

    if done < chunks:
        keep_awake()
        engine = get_engine()
        config = game_config(cfg.get("game"), engine)
        log("loading both bots")
        neural = make_agent(spec, **params)
        seconds = neural.cfg.time_budget if hasattr(neural, "cfg") else search_config().time_budget
        times = {name: float(seconds[s]) for s, name in STREETS.items()}
        cpu = make_agent(f"search:blueprint:{cpu_bot}", config={"time_budget": times})
        neural.name, cpu.name = "neural bot", "CPU-only bot"
        log(
            f"{2 * deals:,} hands, {done * per_chunk * 2:,} already played; both bots think up to "
            + ", ".join(f"{t:g} s on the {n}" for n, t in times.items())
        )
        try:
            for k in range(done, chunks):
                n = min(per_chunk, deals - k * per_chunk)
                chunk, _ = play_chunk(neural, cpu, config, n, args.seed + k, engine)
                data["chunks"].append(chunk)
                save(out, data)
                x = np.concatenate([c["adjusted"] for c in data["chunks"]])
                r = win_rate(x, config.big_blind, 2, n_boot=500)
                per_deal = sum(c["seconds"] for c in data["chunks"]) / len(x)
                left = per_deal * (deals - len(x)) / 3600
                log(
                    f"{2 * len(x):,}/{2 * deals:,} hands, about {left:.1f} h left "
                    f"(so far, not a verdict: neural bot {r.mbb_per_hand:+.0f} mbb/hand, "
                    f"{r.ci_low:+.0f} to {r.ci_high:+.0f})"
                )
        except KeyboardInterrupt:
            print(
                f"\nStopped. {len(data['chunks'])} of {chunks} chunks are saved in {out}. The same"
            )
            print("command continues the match.")
            return 130

    bb = int((cfg.get("game") or {}).get("big_blind", 100))
    x = np.concatenate([c["adjusted"] for c in data["chunks"]])
    r = win_rate(x, bb, 2)
    print()
    print("\n".join(summarise(data, bb)).replace("  B ", "  CPU-only bot, "))
    print()
    print(verdict(r.ci_low, r.ci_high, r.mbb_per_hand, 2 * len(x)))
    for key, who in (("search_stats", "neural"), ("b_search_stats", "CPU-only")):
        fell = sum(bool(s.get("fallback")) for c in data["chunks"] for s in c.get(key, []))
        if fell:
            print(
                f"Careful: the {who} bot's search failed {fell} times and it played its blueprint "
                "there. Find out why before trusting the result."
            )
    return 0


if __name__ == "__main__":
    os.chdir(REPO_ROOT)  # the configs name the bots' files relative to the project
    sys.exit(main())
