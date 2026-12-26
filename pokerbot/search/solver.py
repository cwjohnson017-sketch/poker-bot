"""Range-vs-range CFR (DCFR or CFR+) over a :class:`~pokerbot.search.tree.SubgameTree`.

Every player's range is a vector over the 1326 hole combos. Regrets, the
strategy sum and the current strategy have one row of 1326 per **edge** (the
action into a child node), in the compact order of :mod:`.edges`; the
``regret`` / ``strat_sum`` / ``sigma`` attributes are copies in the dense layout
``[D, A, 1326]`` (``D`` decision nodes, player 0's first; ``A`` the widest action
set) that strategies are passed around in. One iteration updates player 0, then
player 1 (alternating updates); each update is

1. a forward pass for every player whose strategy changed since the last one: a
   child's reach is the parent's reach times the actor's strategy for that
   action, or times the "combo avoids the dealt card" mask at a chance node;
2. terminal values for the updating player ``i`` against ``pi_-i`` (fold,
   showdown, all-in run-outs and depth-limit continuations);
3. a backward pass summing children into parents, deepest first
   (``sigma``-weighted at ``i``'s nodes, plain sums at the opponent's nodes,
   ``chance_weight`` and card masks at chance nodes);
4. at each of ``i``'s nodes, as soon as its value is known: discounted regrets
   plus ``v(child) - v(node)``, strategy-sum accumulation weighted by ``pi_i``,
   and regret matching.

Counterfactual values are the usual vector form:
``v_i(n)(c) = sum_{c' disjoint from c} pi_-i(n)(c') * E[u_i | c, c', n]``.
A chance child's reach is masked by the dealt card and its value enters the
parent with weight ``1 / (52 - |board| - 4)`` (the number of cards that can
come given both hands), so card removal is exact.

DCFR (Brown & Sandholm 2019) with ``alpha = 1.5, beta = 0, gamma = 2``:
after iteration ``t`` positive regrets are multiplied by
``t^a / (t^a + 1)``, negative ones by ``t^b / (t^b + 1)`` and the strategy
sum by ``(t / (t + 1))^g``. The last is applied lazily: iteration ``t`` enters the
sum with weight ``t^g``, which is the same average up to one common factor.
CFR+: regrets floored at zero, strategy sum weighted by ``t`` (linear averaging).

Terminal kernels:

* fold: ``+-stake * (opponent mass disjoint from c)`` (inclusion-exclusion as two
  matmuls through the ``[1326, 52]`` card incidence);
* showdown on a full board: the sorted-strength trick of
  :mod:`pokerbot.search.showdown`, ``O(n)`` per node per iteration;
* all-in before the river: a dense ``[1326, 1326]`` equity-sign matrix per
  distinct board, averaged over enumerated (or sampled) run-outs and built
  once per solve, applied as one batched matmul for all nodes on all boards
  with equally many;
* continuation (depth-limit leaf): blueprint rollouts, see
  :mod:`pokerbot.search.leaf`;
* value (depth-limit leaf with ``leaf_mode="value_net"``): a leaf-value
  provider (:mod:`pokerbot.search.value_leaf`) called with **both** players'
  current reaches at the ``VALUE`` nodes, since a value net is nonlinear in
  both ranges. ``VALUE`` nodes are terminals (no regrets).

Safe resolving: when a ``gadget`` is given, its ``player`` starts at a
terminate/enter choice per combo (see :mod:`pokerbot.search.gadget`); their
reach at the root is ``prior * sigma_enter``.
"""

from __future__ import annotations

import itertools
import math
import random
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .combos import NUM_COMBOS, blocked_sum, conflict_matrix, incidence, valid_masks
from .edges import CHANCE_GROUP, Segment, edge_layout
from .leaf import RolloutSet
from .showdown import ShowdownTables, combo_strengths
from .tree import CHANCE, CONTINUATION, DECISION, FOLD_NODE, LEAF, SHOWDOWN, VALUE, SubgameTree

C = NUM_COMBOS


@dataclass
class SolverConfig:
    algorithm: str = "dcfr"  # "dcfr" | "cfr+"
    alpha: float = 1.5
    beta: float = 0.0
    gamma: float = 2.0
    # DCFR with negative regrets dropped to zero after every update, as CFR+ does, instead
    # of kept and discounted by ``beta``. On 16 river subgames of the v4 spec: 19% less
    # exploitable after 75-300 iterations, better in 43 of 48 comparisons
    regret_floor: bool = False
    iterations: int = 1000
    time_budget: float | None = None  # seconds for the iteration loop
    max_runouts: int = 48  # all-in run-outs per board before sampling
    allin_mode: str = "auto"  # "dense" | "runouts" | "auto"
    dense_min_nodes: int = 4  # auto: dense on CUDA, or on CPU for boards with this many nodes
    chunk_rows: int = 4096  # rows per call of the sorted-strength showdown kernel
    segment_rows: int = 2048  # rows of 1326 per elementwise kernel in the tree passes
    dtype: str = "float32"
    seed: int = 0
    # replay each DCFR iteration as a CUDA graph (RangeSolver.solve) when the tree's
    # terminals allow it: one launch instead of hundreds of small kernels per iteration.
    # Depth-0 turn searches (about 180 nodes) run 74% more iterations in 2 s; 20k-node
    # flop searches, GPU-bound, 3% more in 4 s (docs/value_net_eval.md, Round 4)
    cuda_graph: bool = True
    graph_max_nodes: int = 32768  # larger trees solve eagerly


def runouts_for(
    board: tuple[int, ...], max_runouts: int, seed: int
) -> tuple[list[tuple[int, ...]], float]:
    """Run-outs of an incomplete board (all, or ``max_runouts`` sampled without
    replacement) and the scale ``|All| / (|S| * N_k)`` that makes their sum an
    unbiased estimate of the expectation over run-outs disjoint from both hands."""
    k = 5 - len(board)
    avail = [c for c in range(52) if c not in board]
    total = math.comb(len(avail), k)
    n_k = math.comb(len(avail) - 4, k)
    if total <= max_runouts:
        runouts = list(itertools.combinations(avail, k))
    else:
        rng = random.Random(hash((seed, board)) & 0xFFFFFFFF)
        seen: set = set()
        while len(seen) < max_runouts:
            seen.add(tuple(sorted(rng.sample(avail, k))))
        runouts = sorted(seen)
    return runouts, total / (len(runouts) * n_k)


def allin_matrix(
    board: tuple[int, ...], max_runouts: int, device: torch.device, dtype: torch.dtype, seed: int
) -> torch.Tensor:
    """``E[c, c']``: expected ``sign(s(c) - s(c'))`` over the run-outs of an
    incomplete board, zero for conflicting or blocked pairs, so that the
    all-in value of ``c`` is ``stake * (E @ pi)(c)``."""
    runouts, scale = runouts_for(board, max_runouts, seed)
    full = torch.tensor([list(board) + list(r) for r in runouts], device=device)
    S = combo_strengths(full)  # [R, C], -1 for blocked combos
    # G[c, c'] = number of run-outs where c beats c' (both unblocked); E = G - G^T.
    # Blocked combos have strength -1: requiring the loser to be unblocked is enough.
    G = torch.zeros(C, C, device=device, dtype=torch.int32)
    for s in range(0, S.shape[0], 16):
        st = S[s : s + 16]
        valid = st >= 0
        G += ((st[:, :, None] > st[:, None, :]) & valid[:, None, :]).sum(0, dtype=torch.int32)
    E = (G - G.t()).to(dtype)
    E *= ~conflict_matrix(device)
    return E * scale


class TerminalRows:
    """Where :meth:`TerminalEvaluator.evaluate` reads reaches and writes values when
    the solver's buffers are not in tree order: per terminal group the reach rows
    of each player (``src``) and the value rows (``row``), looked up once."""

    def __init__(
        self,
        term: TerminalEvaluator,
        row: torch.Tensor,
        src: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        groups = term.groups()
        self.write = {k: row[ids] for k, ids in groups.items()}
        self.read = tuple(
            groups if src is None else {k: src[p][ids] for k, ids in groups.items()} for p in (0, 1)
        )


class TerminalEvaluator:
    """Values of every terminal-like node for one player given the opponent's reach
    (and both reaches for ``VALUE`` nodes)."""

    def __init__(
        self,
        tree: SubgameTree,
        cfg: SolverConfig,
        rollouts: RolloutSet | None,
        value_leaves: Any = None,
    ):
        dev = tree.device
        self.dtype = getattr(torch, cfg.dtype)
        self.chunk = cfg.chunk_rows
        kind = tree.kind
        blen = torch.tensor([len(b) for b in tree.boards], device=dev)
        self.board_valid = valid_masks(tree.boards, dev)
        # folds
        self.fold_ids = (kind == FOLD_NODE).nonzero().flatten()
        self.fold_folder = tree.folder[self.fold_ids]
        self.fold_stake = (
            tree.contrib[self.fold_ids, self.fold_folder].to(self.dtype)
            if len(self.fold_ids)
            else torch.zeros(0, device=dev, dtype=self.dtype)
        )
        self.fold_valid = self.board_valid[tree.board_id[self.fold_ids]]
        # blocked_sum(r) = r + S @ (1/2 - inc^T) with S = r @ inc, the mass per card:
        # two matmuls instead of a gather of every combo's two cards
        self.inc = incidence(dev, self.dtype)
        self.fold_m = (0.5 - self.inc).t().contiguous()
        self.fold_coef = [
            torch.where(self.fold_folder == p, -self.fold_stake, self.fold_stake)[:, None]
            for p in (0, 1)
        ]
        # showdowns on a full board
        sd = kind == SHOWDOWN
        full = sd & (blen[tree.board_id] == 5)
        self.sd_ids = full.nonzero().flatten()
        sd_boards = sorted({int(b) for b in tree.board_id[self.sd_ids].tolist()})
        self.sd_tables = ShowdownTables([tree.boards[b] for b in sd_boards], dev)
        remap = {b: i for i, b in enumerate(sd_boards)}
        self.sd_tid = torch.tensor(
            [remap[int(b)] for b in tree.board_id[self.sd_ids].tolist()],
            dtype=torch.long,
            device=dev,
        )
        self.sd_stake = tree.contrib[self.sd_ids].min(1).values.to(self.dtype)
        # all-in run-outs: a dense matrix per board, or one kernel row per run-out
        part = sd & ~full
        mode = cfg.allin_mode
        dense_boards: dict[int, list[tuple[int, torch.Tensor]]] = {}  # nodes -> boards
        part_ids = part.nonzero().flatten()
        rows_node: list[int] = []
        rows_board: list[tuple] = []
        rows_coef: list[float] = []
        for b in sorted({int(x) for x in tree.board_id[part_ids].tolist()}):
            ids = part_ids[tree.board_id[part_ids] == b]
            stake = tree.contrib[ids].min(1).values.to(self.dtype)
            dense = mode == "dense" or (
                mode == "auto" and (dev.type == "cuda" or len(ids) >= cfg.dense_min_nodes)
            )
            if dense:
                dense_boards.setdefault(len(ids), []).append((b, ids))
                continue
            runouts, scale = runouts_for(tree.boards[b], cfg.max_runouts, cfg.seed)
            for n, m in zip(ids.tolist(), stake.tolist(), strict=True):
                for r in runouts:
                    rows_node.append(n)
                    rows_board.append(tuple(tree.boards[b]) + tuple(r))
                    rows_coef.append(m * scale)
        # boards with equally many all-in nodes share one batched matmul:
        # (node ids [B * m], stakes [B * m, 1], matrices E^T [B, C, C])
        self.allin: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for boards in dense_boards.values():
            ids = torch.cat([i for _, i in boards])
            stake = tree.contrib[ids].min(1).values.to(self.dtype)
            Et = torch.empty(len(boards), C, C, device=dev, dtype=self.dtype)
            for j, (b, _) in enumerate(boards):
                E = allin_matrix(tree.boards[b], cfg.max_runouts, dev, self.dtype, cfg.seed)
                Et[j] = E.t()
            self.allin.append((ids, stake[:, None], Et))
        uniq = sorted(set(rows_board))
        self.ro_tables = ShowdownTables(uniq, dev)
        pos = {bd: i for i, bd in enumerate(uniq)}
        self.ro_node = torch.tensor(rows_node, dtype=torch.long, device=dev)
        self.ro_tid = torch.tensor([pos[bd] for bd in rows_board], dtype=torch.long, device=dev)
        self.ro_coef = torch.tensor(rows_coef, dtype=self.dtype, device=dev)
        # continuations
        self.rollouts = rollouts
        conts = (kind == CONTINUATION).nonzero().flatten()
        if len(conts) and rollouts is None:
            raise ValueError("tree has depth-limit leaves but no rollouts were given")
        self.cont_ids = conts
        # value-net leaves: values(player, reach[2, L, C], cached) -> [L, C], rows in the
        # provider's ``ids`` order if it has one, else in ascending node order
        self.value_ids = (kind == VALUE).nonzero().flatten()
        if len(self.value_ids) and value_leaves is None:
            raise ValueError("tree has value-net leaves but no leaf-value provider was given")
        ids = getattr(value_leaves, "ids", None)
        if ids is not None:
            ids = torch.as_tensor(ids, dtype=torch.long, device=dev)
            if not torch.equal(ids.sort().values, self.value_ids):
                raise ValueError("the leaf-value provider does not cover the tree's VALUE nodes")
            self.value_ids = ids
        self.value_leaves = value_leaves

    def groups(self) -> dict[str, torch.Tensor]:
        """Tree node ids of each group of terminals (:class:`TerminalRows`)."""
        out = {
            "fold": self.fold_ids,
            "showdown": self.sd_ids,
            "runout": self.ro_node,
            "continuation": self.cont_ids,
            "value": self.value_ids,
        }
        out.update({f"allin{j}": ids for j, (ids, _, _) in enumerate(self.allin)})
        return out

    def evaluate(
        self,
        player: int,
        opp: torch.Tensor,
        v: torch.Tensor,
        reach: torch.Tensor | Sequence[torch.Tensor] | None = None,
        cached: bool = False,
        rows: TerminalRows | None = None,
    ) -> None:
        """Write values of ``player`` into ``v[node]`` for all terminal-like
        nodes; ``opp`` is the opponent's reach ``[N, C]``, ``reach`` both
        players' reach (``[2, N, C]`` or a pair of ``[N, C]``; needed when the tree
        has ``VALUE`` nodes). ``cached`` lets the leaf-value provider reuse
        earlier net outputs (``leaf.net_every``); the solver sets it for regret
        updates only. ``rows`` says where the nodes' rows are when ``opp``,
        ``reach`` and ``v`` are not in tree order."""
        if rows is None:
            rd = wr = self.groups()
            reads = (rd, rd)
        else:
            reads, wr = rows.read, rows.write
            rd = reads[1 - player]
        if len(self.fold_ids):
            r = opp.index_select(0, rd["fold"]).mul_(self.fold_valid)
            r.addmm_(r @ self.inc, self.fold_m)
            v.index_copy_(0, wr["fold"], r.mul_(self.fold_valid).mul_(self.fold_coef[player]))
        n = len(self.sd_ids)
        for s in range(0, n, self.chunk):
            sl = slice(s, s + self.chunk)
            r = opp.index_select(0, rd["showdown"][sl])
            out = self.sd_tables.showdown(r, self.sd_tid[sl])
            v.index_copy_(0, wr["showdown"][sl], out * self.sd_stake[sl, None])
        for j, (_, stake, Et) in enumerate(self.allin):
            r = opp.index_select(0, rd[f"allin{j}"]).mul_(stake)
            out = torch.bmm(r.view(len(Et), -1, C), Et)
            v.index_copy_(0, wr[f"allin{j}"], out.view(-1, C))
        n = len(self.ro_node)
        if n:
            v.index_fill_(0, wr["runout"], 0.0)
        for s in range(0, n, self.chunk):
            sl = slice(s, s + self.chunk)
            r = opp.index_select(0, rd["runout"][sl])
            out = self.ro_tables.showdown(r, self.ro_tid[sl])
            v.index_add_(0, wr["runout"][sl], out * self.ro_coef[sl, None])
        if len(self.cont_ids):
            r = opp.index_select(0, rd["continuation"])
            out = self.rollouts.values(player, r, self.chunk)
            v.index_copy_(0, wr["continuation"], out.to(v.dtype))
        if len(self.value_ids):
            if reach is None:
                raise ValueError("value-net leaves need both players' reach")
            r = torch.stack([reach[p].index_select(0, reads[p]["value"]) for p in (0, 1)])
            out = self.value_leaves.values(player, r, cached)
            v.index_copy_(0, wr["value"], out.to(v.dtype))


class RangeSolver:
    def __init__(
        self,
        tree: SubgameTree,
        ranges: torch.Tensor,
        cfg: SolverConfig | None = None,
        rollouts: RolloutSet | None = None,
        gadget: Any = None,
        locked: dict[int, torch.Tensor] | None = None,
        terminals: TerminalEvaluator | None = None,
        value_leaves: Any = None,
    ) -> None:
        self.tree = tree
        self.cfg = cfg or SolverConfig()
        if self.cfg.algorithm not in ("dcfr", "cfr+"):
            raise ValueError(f"unknown algorithm {self.cfg.algorithm!r}")
        dev = tree.device
        self.device = dev
        self.dtype = getattr(torch, self.cfg.dtype)
        N = tree.num_nodes
        self.N = N
        root_valid = self.board_valid_root = valid_masks([tree.boards[0]], dev)[0]
        self.ranges = ranges.to(dev, self.dtype) * root_valid
        # decision nodes, player 0 first
        is_dec = (tree.kind == DECISION) | (tree.kind == LEAF)
        d0 = (is_dec & (tree.actor == 0)).nonzero().flatten()
        d1 = (is_dec & (tree.actor == 1)).nonzero().flatten()
        self.dec_nodes = torch.cat([d0, d1])
        self.D0 = len(d0)
        self.Dn = len(self.dec_nodes)
        self.dec_index = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.dec_index[self.dec_nodes] = torch.arange(self.Dn, device=dev)
        nch = tree.num_children[self.dec_nodes]
        self.A = max(1, int(nch.max())) if self.Dn else 1
        self.legal = torch.arange(self.A, device=dev)[None, :] < nch[:, None]  # [D, A]
        lf = self.legal.to(self.dtype)
        self.uniform = (lf / lf.sum(1, keepdim=True).clamp(min=1))[:, :, None].expand(-1, -1, C)
        self.locked = torch.zeros(self.Dn, dtype=torch.bool, device=dev)
        lock_nodes = torch.zeros(N, dtype=torch.bool, device=dev)
        if locked:
            lock_nodes[torch.tensor(list(locked), device=dev)] = True
            self.locked = lock_nodes[self.dec_nodes]
        # one row per edge, at the row of the child node (:mod:`.edges`)
        lay = self.layout = edge_layout(tree, lock_nodes, self.dtype, self.cfg.segment_rows)
        d, slot = self.legal.nonzero(as_tuple=True)
        self._edge_d, self._edge_slot = d, slot  # the decision edges in dense order ...
        self._edge_row = lay.row[tree.first_child[self.dec_nodes[d]] + slot]  # ... and their rows
        self._regret = torch.zeros(N, C, device=dev, dtype=self.dtype)
        self._strat = torch.zeros_like(self._regret)
        self._sigma = torch.ones_like(self._regret)
        for g in lay.segments:
            if g.p != CHANCE_GROUP:
                self._sigma[g.s : g.e] = 1.0 / g.k
        for node, strat in (locked or {}).items():
            n = int(tree.num_children[node])
            s = torch.as_tensor(strat, dtype=self.dtype, device=dev)
            s = s[None].expand(C, n) if s.dim() == 1 else s
            s = s / s.sum(1, keepdim=True).clamp(min=1e-30)
            self._sigma[self._rows_of(node)] = s.t()
        # scratch: per player, the reach on the rows of its own and chance edges
        # (valid unless marked stale), and the values of the updating player
        self._reach = [torch.empty_like(self._regret) for _ in range(2)]
        self._stale = [True, True]
        self._v = torch.empty_like(self._regret)
        self.terminals = terminals or TerminalEvaluator(tree, self.cfg, rollouts, value_leaves)
        self._rows = TerminalRows(self.terminals, lay.row, lay.src)
        self.set_gadget(gadget)
        self.t = 0
        self.iterations_done = 0
        self.solve_time = 0.0
        self._dc: torch.Tensor | None = None  # DCFR factors (a, b, w) while capturing a graph
        self.graph_iterations = 0  # iterations replayed from a CUDA graph

    def set_gadget(self, gadget: Any) -> None:
        """Attach the safe-resolving gadget (or ``None``) before solving, e.g. once
        its terminate values have been computed on this solver's own tree."""
        self.gadget = gadget
        self._stale = [True, True]
        if gadget is not None:
            dev = self.device
            self.g_prior = gadget.prior.to(dev, self.dtype) * self.board_valid_root
            self.g_term = gadget.terminate.to(dev, self.dtype)
            self.g_regret = torch.zeros(2, C, device=dev, dtype=self.dtype)
            self.g_enter = torch.full((C,), 0.5, device=dev, dtype=self.dtype)

    # -- strategies in the dense layout ---------------------------------------

    def _rows_of(self, node: int) -> slice:
        """The rows of the edges below decision ``node``."""
        first = int(self.layout.row[self.tree.first_child[node]])
        return slice(first, first + int(self.tree.num_children[node]))

    def _dense(self, x: torch.Tensor) -> torch.Tensor:
        """Edge rows ``[N, C]`` -> ``[D, A, C]``, zero at slots without an action."""
        out = x.new_zeros(self.Dn, self.A, C)
        out[self._edge_d, self._edge_slot] = x[self._edge_row]
        return out

    def _edges(self, sigma: torch.Tensor) -> torch.Tensor:
        """A dense strategy ``[D, A, C]`` -> edge rows ``[N, C]``."""
        out = torch.ones_like(self._sigma)
        out[self._edge_row] = sigma[self._edge_d, self._edge_slot].to(self.dtype)
        return out

    @property
    def regret(self) -> torch.Tensor:
        """A copy of the regrets, ``[D, A, C]``."""
        return self._dense(self._regret)

    @property
    def strat_sum(self) -> torch.Tensor:
        """A copy of the strategy sum, ``[D, A, C]`` (DCFR: iteration ``t`` weighs ``t^gamma``)."""
        return self._dense(self._strat)

    @property
    def sigma(self) -> torch.Tensor:
        """A copy of the current strategy, ``[D, A, C]``. Change it with :meth:`set_strategy`."""
        return self._dense(self._sigma)

    def strategy_at(self, decisions: torch.Tensor) -> torch.Tensor:
        """The current strategy ``[n, A, C]`` of the decisions with these indices
        (positions in ``dec_nodes``)."""
        out = self._sigma.new_zeros(len(decisions), self.A, C)
        i, slot, rows = self._slots(decisions)
        out[i, slot] = self._sigma[rows]
        return out

    def set_strategy(
        self, decisions: torch.Tensor, strategy: torch.Tensor, average: bool = False
    ) -> None:
        """Overwrite the current strategy of these decisions with ``[n, A, C]``, and with
        ``average`` the average strategy too. Writing into ``sigma``, ``strat_sum`` or
        ``regret`` changes nothing: they are copies."""
        i, slot, rows = self._slots(decisions)
        self._sigma[rows] = strategy[i, slot].to(self.device, self.dtype)
        if average:
            self._strat[rows] = self._sigma[rows]
        self._stale = [True, True]

    def _slots(self, decisions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i, slot = self.legal[decisions].nonzero(as_tuple=True)
        nodes = self.dec_nodes[decisions]
        return i, slot, self.layout.row[self.tree.first_child[nodes[i]] + slot]

    # -- passes -------------------------------------------------------------

    def root_reach(self, sigma_enter: torch.Tensor | None = None) -> torch.Tensor:
        r = self.ranges.clone()
        if self.gadget is not None:
            g = self.g_enter if sigma_enter is None else sigma_enter
            r[self.gadget.player] = self.g_prior * g
        return r

    def _down(self, p: int, sigma: torch.Tensor, root: torch.Tensor) -> None:
        """Player ``p``'s reach from ``root [C]`` under the edge rows ``sigma``,
        into ``_reach[p]`` (on the rows of ``p``'s and the chance edges)."""
        R = self._reach[p]
        R[0] = root
        for g in self.layout.down[p]:
            par = R.index_select(0, g.src_par[p]).unsqueeze(1)
            by = g.mask if g.p == CHANCE_GROUP else sigma[g.s : g.e].view(g.m, g.k, C)
            torch.mul(par, by, out=R[g.s : g.e].view(g.m, g.k, C))

    def _up(self, i: int, sigma: torch.Tensor, mode: str) -> torch.Tensor:
        """Sum the terminal values in ``_v`` up the tree for player ``i``.
        ``mode``: "value" plays the edge rows ``sigma``, "br" maximises at ``i``'s
        nodes, "update" plays ``sigma`` and updates ``i``'s regrets, strategy sum
        and current strategy. All children of a parent are in one segment, so a
        segment is updated as soon as its parents' values are known."""
        v = self._v
        for g in self.layout.up:
            cv = v[g.s : g.e].view(g.m, g.k, C)
            if g.p == CHANCE_GROUP:
                out = (cv * g.mask_w).sum(1)
            elif g.p != i:
                out = cv.sum(1)
            elif mode == "br":
                out = cv.amax(1)
            else:
                out = (cv * sigma[g.s : g.e].view(g.m, g.k, C)).sum(1)
            v.index_copy_(0, g.par, out)
            if mode == "update" and g.p == i and not g.locked:
                self._update_segment(i, g, cv, out.unsqueeze(1))
        return v

    def forward(self, sigma: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
        """Both players' reach ``[2, N, C]`` (tree order) under the dense strategy
        ``sigma [D, A, C]`` from the root reaches ``root [2, C]``."""
        return self._forward(self._edges(sigma), root)

    def _forward(self, edges: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
        self._stale = [True, True]
        out = self._sigma.new_empty(2, self.N, C)
        for p in (0, 1):
            self._down(p, edges, root[p])
            torch.index_select(self._reach[p], 0, self.layout.src[p], out=out[p])
        return out

    def backward(
        self,
        i: int,
        sigma: torch.Tensor,
        opp: torch.Tensor,
        best_response: bool = False,
        reach: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Values ``[N, C]`` of player ``i`` (tree order); ``opp`` is the opponent's
        reach, ``reach`` both players' (``[2, N, C]``, for value-net leaves)."""
        rows = TerminalRows(self.terminals, self.layout.row, None)
        self.terminals.evaluate(i, opp, self._v, reach, rows=rows)
        v = self._up(i, self._edges(sigma), "br" if best_response else "value")
        return v.index_select(0, self.layout.row)

    # -- CFR ----------------------------------------------------------------

    def _dcfr_factors(self, t: int) -> tuple[float, float, float]:
        """DCFR's positive-regret and negative-regret factors after iteration
        ``t - 1``, and the weight of iteration ``t`` in the strategy sum."""
        cfg = self.cfg
        tp = t - 1
        a = tp**cfg.alpha / (tp**cfg.alpha + 1)
        b = tp**cfg.beta / (tp**cfg.beta + 1)
        return a, b, float(t) ** cfg.gamma

    def _update_segment(self, i: int, g: Segment, cv: torch.Tensor, vpar: torch.Tensor) -> None:
        """Discount, add instantaneous regrets ``cv - vpar`` (children and parent
        values), add to the strategy sum and regret-match player ``i``'s segment."""
        a, b, w = self._factors
        R = self._regret[g.s : g.e].view(g.m, g.k, C)
        sig = self._sigma[g.s : g.e].view(g.m, g.k, C)
        inst = cv - vpar
        if self.cfg.algorithm == "dcfr":
            torch.addcmul(inst, R, torch.where(R > 0, a, b), out=R)
        else:
            R += inst
        if self.cfg.regret_floor or self.cfg.algorithm == "cfr+":
            R.clamp_(min=0)
        reach = self._reach[i].index_select(0, g.src_par[i]).unsqueeze(1)
        self._strat[g.s : g.e].view(g.m, g.k, C).addcmul_(reach.mul_(w), sig)
        torch.clamp(R, min=0, out=sig)
        tot = sig.sum(1, keepdim=True)
        pos = tot > 0
        scale = torch.where(pos, 1.0 / tot.clamp(min=1e-30), 0.0)
        torch.addcmul((~pos).to(self.dtype) / g.k, sig, scale, out=sig)

    def _update(self, i: int) -> None:
        if self.cfg.algorithm == "cfr+":
            self._factors = (1.0, 1.0, float(self.t))
        elif self._dc is not None:  # inside a CUDA graph: device scalars, set before each replay
            self._factors = tuple(self._dc.unbind(0))
        else:
            self._factors = self._dcfr_factors(self.t) if self.t >= 2 else (1.0, 1.0, 1.0)
            # torch.where on two Python floats: the default dtype, in float64 solves too
        gadget = self.gadget is not None and i == self.gadget.player
        if gadget and self.cfg.algorithm == "dcfr" and self.t >= 2:
            a, b, _ = self._factors
            self.g_regret.mul_(torch.where(self.g_regret > 0, a, b))
        if any(self._stale):
            root = self.root_reach()
            for p in (0, 1):
                if self._stale[p]:
                    self._down(p, self._sigma, root[p])
                    self._stale[p] = False
        self.terminals.evaluate(
            i, self._reach[1 - i], self._v, self._reach, cached=True, rows=self._rows
        )
        v = self._up(i, self._sigma, "update")
        self._stale[i] = True
        if gadget:
            self._gadget_update(v[0])

    def _gadget_update(self, v_enter: torch.Tensor) -> None:
        e = self.g_enter
        vt = self.g_term
        vg = (1 - e) * vt + e * v_enter
        self.g_regret[0] += vt - vg
        self.g_regret[1] += v_enter - vg
        if self.cfg.algorithm == "cfr+":
            self.g_regret.clamp_(min=0)
        pos = self.g_regret.clamp(min=0)
        s = pos.sum(0)
        # in place: a CUDA graph reads g_enter's storage on every replay
        self.g_enter.copy_(torch.where(s > 0, pos[1] / s.clamp(min=1e-30), torch.full_like(s, 0.5)))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # -- CUDA graphs ----------------------------------------------------------

    def graph_ok(self) -> bool:
        """Whether :meth:`solve` may replay iterations from a CUDA graph: CUDA,
        ``cfg.cuda_graph``, at most ``cfg.graph_max_nodes`` nodes, DCFR (CFR+
        weights the strategy sum by ``t`` on the host), no rollout leaves, and a
        value-leaf provider, if the tree has ``VALUE`` nodes, that declares
        ``graph_safe`` (no host syncs or host-side state in its regret-update
        calls)."""
        cfg = self.cfg
        if not (cfg.cuda_graph and self.device.type == "cuda" and cfg.algorithm == "dcfr"):
            return False
        if self.tree.num_nodes > cfg.graph_max_nodes:
            return False
        term = self.terminals
        if not isinstance(term, TerminalEvaluator) or len(term.cont_ids):
            return False
        return len(term.value_ids) == 0 or getattr(term.value_leaves, "graph_safe", False) is True

    def _dcfr_factors_dev(self, t: torch.Tensor) -> torch.Tensor:
        """:meth:`_dcfr_factors` on the device from a float64 scalar ``t``, rounded
        as the eager path uses them: ``torch.where(R > 0, a, b)`` on two Python
        floats makes the regret factors the default dtype (float32), while the
        strategy-sum weight multiplies in the solver's dtype. A replay is then the
        same computation as an eager iteration, in float64 solves too."""
        cfg = self.cfg
        tp = t - 1
        pa, pb = tp**cfg.alpha, tp**cfg.beta
        ab = torch.stack([pa / (pa + 1), pb / (pb + 1)]).to(torch.get_default_dtype())
        return torch.cat([ab.to(self.dtype), (t**cfg.gamma).to(self.dtype)[None]])

    def _capture(self) -> tuple[Any, dict]:
        """Run the current iteration eagerly on a side stream (lazy library state
        is set up off the capture), then capture one iteration (both players'
        updates) as a CUDA graph on that stream. The graph reads ``t`` from
        ``graph_t``, which :meth:`solve` sets before each replay. Returns the
        graph (``None`` if capture failed: the solve continues eagerly) and the
        value-leaf provider's counter increments per iteration."""
        dev = self.device
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            self._update(0)
            self._update(1)
        torch.cuda.current_stream(dev).wait_stream(side)
        vl = self.terminals.value_leaves
        keys = [k for k in ("net_calls", "net_rows") if isinstance(getattr(vl, k, None), int)]
        before = {k: getattr(vl, k) for k in keys}
        # kept on the solver: the graph reads and writes these storages on every replay
        self.graph_t = torch.zeros((), dtype=torch.float64, device=dev)
        self.graph_dc = torch.zeros(3, dtype=self.dtype, device=dev)
        graph = torch.cuda.CUDAGraph()
        self._dc = self.graph_dc
        # an iteration leaves the reach buffers as it found them (player 0's current, player
        # 1's stale), so every replay may start where the last one ended
        stale = list(self._stale)
        try:
            with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                self.graph_dc.copy_(self._dcfr_factors_dev(self.graph_t))
                self._update(0)
                self._update(1)
        except Exception as e:  # an op that cannot be captured: no graph for this solver
            warnings.warn(f"CUDA graph capture failed, solving eagerly: {e!r}", stacklevel=3)
            self._graph_failed = True
            graph = None
        finally:
            self._dc = None
            self._stale = stale  # nothing ran, also when the capture failed half-way
        delta = {k: getattr(vl, k) - before[k] for k in keys}
        for k in keys:  # capture runs no work; replays add it back in solve()
            setattr(vl, k, before[k])
        return graph, delta

    @torch.no_grad()
    def solve(self, iterations: int | None = None, time_budget: float | None = None) -> dict:
        """Run DCFR / CFR+ for ``iterations`` (or until ``time_budget`` seconds).
        On CUDA, when :meth:`graph_ok`, iterations from the third on are replayed
        from a CUDA graph captured in this call (freed when it returns): the same
        kernels, without launching hundreds of small ones per iteration."""
        iterations = self.cfg.iterations if iterations is None else iterations
        budget = self.cfg.time_budget if time_budget is None else time_budget
        start = time.perf_counter()
        self._stale = [True, True]
        n = 0
        graph, delta, replays = None, {}, 0
        use_graph = iterations >= 4 and not getattr(self, "_graph_failed", False)
        use_graph = use_graph and self.graph_ok()
        while n < iterations:
            self.t += 1
            if graph is not None:
                self.graph_t.fill_(float(self.t))
                graph.replay()
                replays += 1
            elif use_graph and self.t >= 3:
                graph, delta = self._capture()  # runs this iteration eagerly
                use_graph = False
            else:
                self._update(0)
                self._update(1)
            n += 1
            if budget is not None:
                self._sync()
                if time.perf_counter() - start >= budget:
                    break
        self._sync()
        if graph is not None:
            vl = self.terminals.value_leaves
            for k, d in delta.items():
                setattr(vl, k, getattr(vl, k) + d * replays)
            del graph
        dt = time.perf_counter() - start
        self.iterations_done += n
        self.graph_iterations += replays
        self.solve_time += dt
        return {"iterations": n, "seconds": dt, "graph_iterations": replays}

    # -- results ------------------------------------------------------------

    def _average_rows(self, rows: slice, k: int, locked: bool) -> torch.Tensor:
        """The average strategy ``[m, k, C]`` on the edge rows ``rows`` of parents with
        ``k`` children (the fixed one of ``locked`` parents)."""
        sig = self._sigma[rows].view(-1, k, C)
        if locked:
            return sig
        S = self._strat[rows].view(-1, k, C)
        tot = S.sum(1, keepdim=True)
        return torch.where(tot > 0, S / tot.clamp(min=1e-30), sig)

    def _average_edges(self) -> torch.Tensor:
        out = torch.ones_like(self._sigma)
        for g in self.layout.segments:
            if g.p != CHANCE_GROUP:
                rows = slice(g.s, g.e)
                out[rows] = self._average_rows(rows, g.k, g.locked).reshape(-1, C)
        return out

    def average_strategy(self) -> torch.Tensor:
        """The average strategy, ``[D, A, C]``."""
        return self._dense(self._average_edges())

    def node_strategy(self, node: int, average: bool = True) -> torch.Tensor:
        """``[1326, n_children]`` strategy of the actor at ``node``."""
        d = int(self.dec_index[node])
        if d < 0:
            raise ValueError(f"node {node} is not a decision node")
        rows = self._rows_of(node)
        if average:
            s = self._average_rows(rows, rows.stop - rows.start, bool(self.locked[d]))[0]
        else:
            s = self._sigma[rows]
        return s.t().contiguous()

    def root_strategy(self) -> torch.Tensor:
        return self.node_strategy(self.tree.current_node)

    def _values(
        self, player: int, edges: torch.Tensor, best_response: bool, root: torch.Tensor
    ) -> torch.Tensor:
        """``player``'s values in row order (scratch: valid until the next pass)."""
        self._stale = [True, True]
        for p in (0, 1):
            if p != player or len(self.terminals.value_ids):
                self._down(p, edges, root[p])
        opp = self._reach[1 - player]
        self.terminals.evaluate(player, opp, self._v, self._reach, rows=self._rows)
        return self._up(player, edges, "br" if best_response else "value")

    @torch.no_grad()
    def values(
        self,
        player: int,
        sigma: torch.Tensor | None = None,
        best_response: bool = False,
        root: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Counterfactual values ``[N, C]`` of ``player`` (optionally a best
        response to the other player's strategy in ``sigma``) and the reach
        ``[2, N, C]``, both in tree order."""
        edges = self._average_edges() if sigma is None else self._edges(sigma)
        root = self.root_reach() if root is None else root
        reach = self._forward(edges, root)
        self.terminals.evaluate(
            player, self._reach[1 - player], self._v, self._reach, rows=self._rows
        )
        v = self._up(player, edges, "br" if best_response else "value")
        return v.index_select(0, self.layout.row), reach

    @torch.no_grad()
    def hand_matrix(self, sigma: torch.Tensor | None = None) -> torch.Tensor:
        """``U [C, C]``: player 0's expected chips holding combo ``h`` against
        player 1's combo ``o`` when both play ``sigma`` (default: the average
        strategy); 0 for pairs that share a card or hit the board. For any root
        ranges, player 0's root values are ``U @ r_1`` and player 1's ``-r_0 @ U``.

        With both strategies fixed, a hand pair's value is a sum over the terminals
        of ``pi_0(h) * pi_1(o) * payoff(h, o)``, so every group of terminals that
        shares a payoff matrix is one ``[C, n] @ [n, C]`` product: the whole table
        costs about as much as one value pass, against one pass per opponent hand.

        Value-net leaves must be linear in the reaches: their provider needs
        ``pair_values(a, b)``, the sum over leaves of ``a(h) * b(o) * value(h, o)``.
        Rollout leaves are not supported."""
        term = self.terminals
        if len(term.cont_ids):
            raise ValueError("hand_matrix does not support rollout leaves")
        tree = self.tree
        edges = self._average_edges() if sigma is None else self._edges(sigma)
        self._stale = [True, True]
        for p in (0, 1):
            self._down(p, edges, self.board_valid_root.to(self.dtype))
        weight = torch.ones(self.N, dtype=self.dtype, device=self.device)  # chance, root to node
        for lo, hi in itertools.pairwise(tree.level_start[1:]):
            par = tree.parent[lo:hi]
            own = torch.where(tree.kind[par] == CHANCE, tree.chance_weight[lo:hi], 1.0)
            weight[lo:hi] = weight[par] * own.to(self.dtype)

        def rows(p: int, name: str) -> torch.Tensor:
            return self._reach[p].index_select(0, self._rows.read[p][name])

        disjoint = (~conflict_matrix(self.device)).to(self.dtype)
        U = torch.zeros(C, C, device=self.device, dtype=self.dtype)
        if len(term.fold_ids):
            w = term.fold_coef[0] * weight[term.fold_ids][:, None]
            U += ((rows(0, "fold") * w).t() @ rows(1, "fold")) * disjoint
        for name, ids, tid, coef, tables in (
            ("showdown", term.sd_ids, term.sd_tid, term.sd_stake, term.sd_tables),
            ("runout", term.ro_node, term.ro_tid, term.ro_coef, term.ro_tables),
        ):
            if not len(ids):
                continue
            a, b = rows(0, name) * (coef * weight[ids])[:, None], rows(1, name)
            for j, board in enumerate(tables.boards):
                on = (tid == j).nonzero().flatten()
                s = combo_strengths(torch.tensor([list(board)], device=self.device))[0]
                win = torch.sign(s[:, None] - s[None, :]).to(self.dtype)
                win *= (s[:, None] >= 0) & (s[None, :] >= 0)
                U += (a[on].t() @ b[on]) * win * disjoint
        for j, (ids, stake, Et) in enumerate(term.allin):
            a = rows(0, f"allin{j}") * stake * weight[ids][:, None]
            pairs = torch.bmm(
                a.view(len(Et), -1, C).transpose(1, 2), rows(1, f"allin{j}").view(len(Et), -1, C)
            )
            U += (pairs * Et.transpose(1, 2)).sum(0)
        if len(term.value_ids):
            a = rows(0, "value") * weight[term.value_ids][:, None]
            U += term.value_leaves.pair_values(a, rows(1, "value")).to(self.dtype) * disjoint
        return U

    def pair_mass(self, root: torch.Tensor | None = None) -> torch.Tensor:
        r = self.ranges if root is None else root
        return (r[0] * blocked_sum(r[1])).sum()

    @torch.no_grad()
    def exploitability(self) -> dict:
        """Exact best responses of both players against the average strategy
        on the plain ranges (no gadget), in chips per hand."""
        sigma = self._average_edges()
        root = self.ranges
        Z = self.pair_mass(root)
        br, ev = [], []
        for p in (0, 1):
            br.append(float((root[p] * self._values(p, sigma, True, root)[0]).sum() / Z))
            ev.append(float((root[p] * self._values(p, sigma, False, root)[0]).sum() / Z))
        nashconv = br[0] + br[1]
        return {
            "br": br,
            "ev": ev,
            "nashconv": nashconv,
            "exploitability": nashconv / 2,
            "pot": int(self.tree.contrib[0].sum()),
        }
