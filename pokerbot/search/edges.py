"""Compact node order for :class:`~.solver.RangeSolver`'s passes.

The solver's tables (regrets, strategy sums, strategies) have one row per
**edge**, stored at the row of the child node, instead of one slot per (decision
node, widest action set). On the production flop tree (18,294 nodes, up to 9
actions, 2 on average) that is 4.5 times less memory to read and write in
every update. The layout is :class:`~.batch_solver.BatchRiverSolver`'s, plus
chance nodes and locked decisions.

**Order.** The root, then the children of player 0's decisions, then those of
player 1's, then the chance children. Each group is sorted by depth, then
locked parents last, then by the number of siblings, then by the tree's (BFS)
node id. Siblings stay together, so a run of ``m`` parents with ``k`` children
each (a :class:`Segment`) views as ``[m, k, 1326]``: regret matching and the
backward pass reduce over dim 1 with no scatter.

**Reaches.** Player ``p``'s reach changes only along ``p``'s own actions and at
chance nodes, so it is stored only on those rows of ``p``'s reach buffer.
``src[p][n]`` is the row that holds ``p``'s reach at node ``n``. When one
player's strategy changes, only that player's buffer is recomputed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .combos import avoids_card
from .tree import CHANCE, DECISION, LEAF, SubgameTree

CHANCE_GROUP = 2  # Segment.p of the children of chance nodes


@dataclass
class Segment:
    """``m`` parents with ``k`` children each: rows ``s .. e - 1``."""

    s: int
    e: int
    m: int
    k: int
    p: int  # actor at the parents, or CHANCE_GROUP
    depth: int  # of the children
    locked: bool  # the parents' strategies are fixed
    par: torch.Tensor  # [m] rows of the parents
    src_par: tuple[torch.Tensor, torch.Tensor]  # per player, [m] reach rows at the parents
    # chance segments: "the combo avoids the dealt card" [m or 1, k, 1326] (one row of
    # parents when all deal the same cards), alone and times the chance weights
    mask: torch.Tensor | None = None
    mask_w: torch.Tensor | None = None


@dataclass
class EdgeLayout:
    """Row order of ``tree`` with its segments (module docstring)."""

    num_nodes: int
    order: torch.Tensor  # row -> tree node id
    row: torch.Tensor  # tree node id -> row
    src: tuple[torch.Tensor, torch.Tensor]  # per player, tree node id -> reach row
    segments: list[Segment]
    down: tuple[list[Segment], list[Segment]] = field(init=False)  # per player: forward pass
    up: list[Segment] = field(init=False)  # backward pass, deepest first

    def __post_init__(self) -> None:
        by_depth = sorted(self.segments, key=lambda g: g.depth)
        self.down = tuple([g for g in by_depth if g.p in (p, CHANCE_GROUP)] for p in (0, 1))
        self.up = by_depth[::-1]


def edge_layout(
    tree: SubgameTree, locked: torch.Tensor, dtype: torch.dtype, segment_rows: int
) -> EdgeLayout:
    """The layout of ``tree``; ``locked [N]`` marks decision nodes whose strategy
    is fixed. Segments hold at most ``segment_rows`` rows (whole parents)."""
    dev = tree.device
    N = tree.num_nodes

    def host(x: torch.Tensor) -> np.ndarray:
        return x.cpu().numpy()

    parent, depth, kind = host(tree.parent), host(tree.depth), host(tree.kind)
    actor, nch = host(tree.actor), host(tree.num_children)
    lock = host(locked)
    par = np.maximum(parent, 0)
    group = np.full(N, -1)
    pk = kind[par]
    decided = (pk == DECISION) | (pk == LEAF)
    group[decided] = actor[par][decided]
    group[pk == CHANCE] = CHANCE_GROUP
    group[0] = -1  # the root comes first
    sib, plock = nch[par], lock[par].astype(np.int64)
    sib[0] = plock[0] = 0
    order = np.lexsort((np.arange(N), sib, plock, depth, group))
    row = np.empty(N, dtype=np.int64)
    row[order] = np.arange(N)

    src = np.zeros((2, N), dtype=np.int64)
    starts = tree.level_start
    for d in range(1, len(starts) - 1):
        n = np.arange(starts[d], starts[d + 1])
        for p in (0, 1):
            own = (group[n] == p) | (group[n] == CHANCE_GROUP)
            src[p, n] = np.where(own, row[n], src[p, par[n]])

    def ids(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev)

    key = np.stack([group, depth, plock, sib])[:, order]
    cuts = np.flatnonzero((key[:, 1:] != key[:, :-1]).any(0)) + 1 if N > 1 else np.zeros(0, int)
    cuts = [int(c) for c in cuts] + [N]
    avoid = avoids_card(dev).to(dtype)
    segments: list[Segment] = []
    lo = 1
    for hi in cuts:
        if hi <= lo:  # the root's own run
            continue
        p, d, lk, k = (int(x) for x in key[:, lo])
        step = max(1, segment_rows // k) * k
        for s in range(lo, hi, step):
            e = min(hi, s + step)
            m = (e - s) // k
            nodes = order[s:e]
            parents = par[nodes[::k]]
            g = Segment(
                s=s,
                e=e,
                m=m,
                k=k,
                p=p,
                depth=d,
                locked=bool(lk),
                par=ids(row[parents]),
                src_par=(ids(src[0, parents]), ids(src[1, parents])),
            )
            if p == CHANCE_GROUP:
                sel = ids(nodes)
                cards = tree.deal_card[sel].view(m, k)
                w = tree.chance_weight[sel].to(dtype).view(m, k)
                if bool((cards == cards[:1]).all()) and bool((w == w[:1]).all()):
                    cards, w = cards[:1], w[:1]
                g.mask = avoid[cards]
                g.mask_w = g.mask * w[:, :, None]
            segments.append(g)
        lo = hi
    return EdgeLayout(N, ids(order), ids(row), (ids(src[0]), ids(src[1])), segments)


__all__ = ["CHANCE_GROUP", "EdgeLayout", "Segment", "edge_layout"]
