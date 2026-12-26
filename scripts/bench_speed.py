#!/usr/bin/env python
"""How fast the training code is on this machine, against the solver it replaced.

python scripts/bench_speed.py                    # on the GPU, about 3 minutes
python scripts/bench_speed.py --device cpu --max-nodes 2000 --river-batch 4   # a dry run

1. **Flop solve**: ms per DCFR iteration on a production flop tree, with
   production's leaf net if ``--leaf-net`` exists (else with free leaves).
2. **Preflop class values**: seconds per flop solve of ``scripts/solve_preflop.py``'s
   second step.
3. **River data**: samples per second of ``scripts/gen_value_data.py``'s solves, by
   pot size, at a fixed iteration count and to a fixed accuracy.

The replaced solver is ``tests/search/reference_solver.py``. It runs without the CUDA
graph replay it used to have, worth about 3% on flop trees.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pokerbot.blueprint.deepcfr.config import spec_from_dict  # noqa: E402
from pokerbot.config import load_yaml  # noqa: E402
from pokerbot.engine_select import get_engine  # noqa: E402
from pokerbot.search import value_ranges as vr  # noqa: E402
from pokerbot.search.abstract import make_state  # noqa: E402
from pokerbot.search.batch_solver import BatchRiverSolver, river_tree  # noqa: E402
from pokerbot.search.combos import blocked_sum, valid_mask  # noqa: E402
from pokerbot.search.preflop_solve import class_values  # noqa: E402
from pokerbot.search.solver import RangeSolver, SolverConfig  # noqa: E402
from pokerbot.search.tree import TreeBuilder, TreeConfig  # noqa: E402
from pokerbot.search.turn_net import load_leaf_predictor  # noqa: E402
from pokerbot.search.value_data import quantise_ranges  # noqa: E402
from pokerbot.search.value_leaf import make_leaf_evaluator  # noqa: E402
from tests.search.reference_solver import ReferenceSolver  # noqa: E402

FLOP = [41, 22, 3]
CLASS_PASSES = 2 * 169  # value passes per flop before RangeSolver.hand_matrix


class FreeLeaves:
    """Leaf values at almost no cost."""

    graph_safe = True

    def values(self, player: int, reach: torch.Tensor, cached: bool = False) -> torch.Tensor:
        return blocked_sum(reach[1 - player])


def timed(fn, device: torch.device) -> float:
    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    t = time.perf_counter()
    fn()
    sync()
    return time.perf_counter() - t


def bench_reference(tree, ranges, leaves, n: int, dev: torch.device) -> tuple[float, float]:
    """Seconds per iteration and per value pass of the replaced solver."""
    solver = ReferenceSolver(tree, ranges, SolverConfig(), value_leaves=leaves)
    solver.solve(3)
    t = timed(partial(solver.solve, n), dev) / n
    return t, sum(timed(partial(solver.values, p), dev) for p in (0, 1)) / 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--leaf-net", default="runs/value_net/turn_v5x.pt")
    ap.add_argument("--max-nodes", type=int, default=20000)
    ap.add_argument("--iterations", type=int, default=30, help="timed flop iterations")
    ap.add_argument("--river-batch", type=int, default=512)
    ap.add_argument("--river-iterations", type=int, default=300)
    ap.add_argument("--tolerance", type=float, default=0.0015)
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(f"# {name}, torch {torch.__version__}")

    spec = spec_from_dict(load_yaml(REPO / "configs" / "deepcfr_4070ti_v4.yaml")["actions"])
    engine = get_engine()
    game = engine.GameConfig(num_players=2, stacks=[10000] * 2, small_blind=50, big_blind=100)
    state = make_state(engine, game, 1, FLOP, [])
    state.apply(engine.Action.raise_to(250))
    state.apply(engine.Action.check_call())
    tc = TreeConfig(spec=spec, depth_streets=1, max_nodes=args.max_nodes, leaf_mode="value_net")
    tree = TreeBuilder(game, 1, FLOP, state.history, (), tc, engine=engine, device=dev).build()
    ranges = torch.rand(2, 1326, generator=torch.Generator().manual_seed(0)) * valid_mask(FLOP)
    ranges = ranges / ranges.sum(1, keepdim=True)

    net = Path(args.leaf_net) if Path(args.leaf_net).is_absolute() else REPO / args.leaf_net
    if net.exists():
        leaves = make_leaf_evaluator(tree, load_leaf_predictor(net, dev))
        print(f"# leaf net {args.leaf_net}")
    else:
        leaves = FreeLeaves()
        print(f"# {args.leaf_net} not found: free leaves, so a real solve is slower")

    print(f"\n1. Flop solve ({tree.num_nodes:,} nodes)")
    t_old, pass_old = bench_reference(tree, ranges, leaves, max(1, args.iterations // 3), dev)
    solver = RangeSolver(tree, ranges, SolverConfig(), value_leaves=leaves)
    solver.solve(5)
    t_new = timed(partial(solver.solve, args.iterations), dev) / args.iterations
    print(f"   before {1e3 * t_old:7.1f} ms per iteration")
    print(f"   now    {1e3 * t_new:7.1f} ms per iteration, {t_old / t_new:.1f}x faster")

    print("\n2. Preflop class values, per flop solve")
    t_cls = timed(partial(class_values, solver), dev)
    before = CLASS_PASSES * pass_old
    print(f"   before {before:7.2f} s ({CLASS_PASSES} value passes, from the time of one)")
    print(f"   now    {t_cls:7.2f} s")
    del solver, leaves, tree

    print(f"\n3. River data, {args.river_batch} subgames per pot size")
    print("   pot (bb)   fixed iterations: error, samples/s    to accuracy: iterations, samples/s")
    for c in (200, 300, 600, 1200, 2500, 5000):
        g = torch.Generator().manual_seed(c)
        st = vr.random_states(args.river_batch, g)
        rt = river_tree(game, c, spec, device=dev)
        rng = quantise_ranges(st["ranges"].to(dev))
        out = []
        for floor in (False, True):
            solver = BatchRiverSolver(
                rt, st["boards"], rng, SolverConfig(regret_floor=floor), device=dev
            )
            if floor:
                t = timed(partial(solver.solve_to, args.tolerance, 1500), dev)
            else:
                t = timed(partial(solver.solve, args.river_iterations), dev)
            ex = float(solver.exploitability()["exploitability"].mean()) / solver.pot
            out.append((solver.iterations_done, ex, args.river_batch / t))
            del solver
        (n0, e0, r0), (n1, _, r1) = out
        print(
            f"   {2 * c / 100:8.0f}   {n0:5d}: {100 * e0:6.3f}% of pot, {r0:6.1f}/s"
            f"            {n1:5d}, {r1:6.1f}/s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
