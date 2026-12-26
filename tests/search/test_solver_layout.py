"""The compact edge layout (:mod:`pokerbot.search.edges`) changes how the solver
stores its tables, not what it computes: every kind of tree gives the reference
solver's strategies, values and gadget state."""

from __future__ import annotations

import pytest
import torch

from pokerbot.engine_select import get_engine
from pokerbot.env.actions import ActionSpec
from pokerbot.search.abstract import make_state
from pokerbot.search.combos import NUM_COMBOS, blocked_sum, valid_mask
from pokerbot.search.edges import CHANCE_GROUP
from pokerbot.search.gadget import Gadget, mixed_prior
from pokerbot.search.leaf import RolloutSet
from pokerbot.search.preflop_solve import class_matrix, class_values, freeze_leaves
from pokerbot.search.solver import RangeSolver, SolverConfig
from pokerbot.search.tree import CHANCE, CONTINUATION, VALUE, TreeConfig, build_tree

from .reference_solver import ReferenceSolver

BOARD = [4, 9, 14, 19, 24]
SMALL = ActionSpec(
    streets=((("fold",), ("check_call",), ("raise", 0.5), ("raise", 1.0), ("allin",)),) * 4,
    max_raises=2,
)
TINY = ActionSpec(streets=((("fold",), ("check_call",), ("allin",)),) * 4, max_raises=1)


def _tree(street: int, spec: ActionSpec, stacks: int = 2000, **kw):
    engine = get_engine()
    cfg = engine.GameConfig(num_players=2, stacks=[stacks] * 2, small_blind=50, big_blind=100)
    s = make_state(engine, cfg, 1, BOARD, [])
    for _ in range(2 * street):
        s.apply(engine.Action.check_call())
    return build_tree(cfg, 1, s.board, s.history, TreeConfig(spec=spec, **kw)), s.board


def _ranges(board, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(2, NUM_COMBOS, generator=g, dtype=torch.float64)
    r[1] *= torch.rand(NUM_COMBOS, generator=g) < 0.4  # hands the opponent never holds
    return r * valid_mask(board)


def _rollouts(tree):
    """A stand-in for blueprint rollouts: linear in the opponent's reach."""
    n = int((tree.kind == CONTINUATION).sum())
    w = torch.rand(n, 1, generator=torch.Generator().manual_seed(5), dtype=torch.float64) - 0.5

    class Linear(RolloutSet):
        def __init__(self):
            pass

        def values(self, player, opp, chunk=0):
            return (w if player == 0 else -w) * opp.sum(1, keepdim=True).expand(-1, NUM_COMBOS)

    return Linear()


class _ToyNet:
    """A stand-in for a value net: nonlinear in both reaches, zero on blocked combos."""

    def __init__(self, tree):
        ids = (tree.kind == VALUE).nonzero().flatten()
        self.valid = torch.stack([valid_mask(tree.boards[int(b)]) for b in tree.board_id[ids]])
        self.stake = tree.contrib[ids, 0].double()[:, None]
        self.hand = torch.rand(NUM_COMBOS, generator=torch.Generator().manual_seed(4)) - 0.5

    def values(self, player, reach, cached=False):
        m = blocked_sum(reach[1 - player]) * self.valid
        edge = (reach[player] * self.hand).sum(1) - (reach[1 - player] * self.hand).sum(1)
        return self.stake * m * torch.tanh(self.hand + 0.01 * edge[:, None])


CASES = {
    "river": dict(street=3, spec=SMALL),
    "turn, chance cards": dict(street=2, spec=TINY, stacks=800),
    "turn, sampled chance cards": dict(street=2, spec=SMALL, chance_cards=3, max_nodes=900),
    "turn, net leaves": dict(
        street=2, spec=SMALL, depth_streets=0, leaf_mode="value_net", max_nodes=3000
    ),
    "flop, net leaves behind chance cards": dict(
        street=1, spec=TINY, stacks=800, depth_streets=1, leaf_mode="value_net", chance_cards=4
    ),
    "flop, rollout leaves": dict(street=1, spec=SMALL, depth_streets=0, max_nodes=3000),
}


def _pair(name: str, cfg: SolverConfig, gadget: bool = False, lock: bool = False):
    tree, board = _tree(**CASES[name])
    ranges = _ranges(board)
    kw = {}
    if bool((tree.kind == CONTINUATION).any()):
        kw["rollouts"] = _rollouts(tree)
    if gadget:
        g = torch.Generator().manual_seed(9)
        term = 200 * (torch.rand(NUM_COMBOS, generator=g, dtype=torch.float64) - 0.3)
        kw["gadget"] = Gadget(1, mixed_prior(ranges[1], valid_mask(board), 0.05).double(), term)
    if lock:
        first = int(tree.first_child[0])
        nodes = [n for n in (0, first) if int(tree.num_children[n]) > 1]
        g = torch.Generator().manual_seed(3)
        kw["locked"] = {
            n: torch.rand(NUM_COMBOS, int(tree.num_children[n]), generator=g) for n in nodes
        }

    def leaves():
        if not bool((tree.kind == VALUE).any()):
            return {}
        return {"value_leaves": _ToyNet(tree)}

    new = RangeSolver(tree, ranges, cfg, **kw, **leaves())
    ref = ReferenceSolver(tree, ranges, cfg, **kw, **leaves())
    return new, ref


def _close(a: torch.Tensor, b: torch.Tensor, rel: float = 1e-9) -> bool:
    return bool((a - b).abs().max() <= rel * max(1.0, float(b.abs().max())))


def _sync(new: RangeSolver, ref: ReferenceSolver) -> None:
    """Give ``new`` exactly the reference's state."""
    edge = torch.zeros(new.N, 1, dtype=new.dtype)
    edge[new._edge_row] = 1  # _edges fills the rows of the root and the chance children with 1
    new._regret = new._edges(ref.regret) * edge
    new._sigma = new._edges(ref.sigma)
    weight = float(ref.t) ** ref.cfg.gamma if ref.cfg.algorithm == "dcfr" else 1.0
    new._strat = new._edges(ref.strat_sum) * weight * edge
    if new.gadget is not None:
        new.g_regret.copy_(ref.g_regret)
        new.g_enter.copy_(ref.g_enter)


def _steps_match(new: RangeSolver, ref: ReferenceSolver, iterations: int) -> None:
    """Every iteration does the same as the reference's from the same state.

    The states are made equal after each one. A combo whose actions are all worth
    the same has regrets of exactly zero up to rounding, and the sign of that
    rounding picks its strategy: from there two free-running solves drift apart,
    however alike they are (two CUDA runs of one solver do)."""
    for _ in range(iterations):
        new.solve(1)
        ref.solve(1)
        want = ref.regret
        scale = max(1.0, float(want.abs().max()))
        assert float((new.regret - want).abs().max()) <= 1e-12 * scale
        clear = want.abs().amax(1, keepdim=True) > 1e-9 * scale  # not a tie
        clear |= ((want == 0) & (new.regret == 0)).all(1, keepdim=True)
        clear |= ref.locked[:, None, None]
        assert float(((new.sigma - ref.sigma).abs() * clear).max()) <= 1e-9
        assert float(clear.double().mean()) > 0.5
        if new.gadget is not None:
            assert _close(new.g_enter, ref.g_enter) and _close(new.g_regret, ref.g_regret)
        _sync(new, ref)
    assert torch.equal(new.sigma, ref.sigma) and torch.equal(new.regret, ref.regret)


def _queries_match(new: RangeSolver, ref: ReferenceSolver) -> None:
    """Average strategy, values, best responses, reaches and exploitability."""
    assert torch.equal(new.dec_nodes, ref.dec_nodes) and torch.equal(new.legal, ref.legal)
    avg = ref.average_strategy()
    assert _close(new.average_strategy(), avg)
    assert _close(new.node_strategy(0), ref.node_strategy(0))
    assert _close(new.node_strategy(0, average=False), ref.node_strategy(0, average=False))
    root = ref.root_reach()
    for p in (0, 1):
        for br in (False, True):
            rv, rr = ref.values(p, best_response=br)
            for sigma in (None, avg):
                v, reach = new.values(p, sigma, best_response=br)
                assert _close(v, rv) and _close(reach, rr), (p, br)
            # the passes on their own, from a dense strategy
            assert _close(new.forward(avg, root), rr)
            assert _close(new.backward(p, avg, rr[1 - p], br, reach=rr), rv), (p, br)
    a, b = new.exploitability(), ref.exploitability()
    assert a["exploitability"] == pytest.approx(b["exploitability"], rel=1e-9, abs=1e-9)
    assert a["ev"] == pytest.approx(b["ev"], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("algorithm", ["dcfr", "cfr+"])
def test_iterations_match_the_reference(name, algorithm):
    new, ref = _pair(name, SolverConfig(algorithm=algorithm, dtype="float64", segment_rows=64))
    _steps_match(new, ref, 6)
    _queries_match(new, ref)
    _steps_match(new, ref, 2)  # the queries left the solver's state alone


@pytest.mark.parametrize("name", ["river", "turn, chance cards", "turn, net leaves"])
def test_gadget_and_locked_decisions_match_the_reference(name):
    cfg = SolverConfig(dtype="float64")
    for gadget, lock in ((True, False), (False, True), (True, True)):
        new, ref = _pair(name, cfg, gadget, lock)
        before = new.sigma
        _steps_match(new, ref, 5)
        _queries_match(new, ref)
        if lock:
            assert bool(new.locked.any())
            assert torch.equal(new.sigma[new.locked], before[new.locked])


@pytest.mark.parametrize("mode", ["dense", "runouts"])
def test_both_allin_modes_match_the_reference(mode):
    new, ref = _pair("turn, chance cards", SolverConfig(dtype="float64", allin_mode=mode))
    _steps_match(new, ref, 4)
    _queries_match(new, ref)


@pytest.mark.parametrize("floor", [False, True])
def test_iterations_as_a_cuda_graph_replays_them(floor):
    """What a replay does, without CUDA: the DCFR factors come from the device
    scalar ``t``, and every iteration starts from the reaches the last one left."""
    cfg = SolverConfig(dtype="float64", regret_floor=floor)
    (eager, _), (graph, _) = (_pair("turn, net leaves", cfg, gadget=True) for _ in range(2))
    eager.solve(9)
    graph.solve(3)
    assert graph._stale == [False, True]
    for t in range(4, 10):
        graph.t = t
        graph._dc = graph._dcfr_factors_dev(torch.tensor(float(t), dtype=torch.float64))
        for i in (0, 1):
            graph._update(i)
        assert graph._stale == [False, True]
    for k in ("_regret", "_strat", "_sigma", "g_regret", "g_enter"):
        assert _close(getattr(graph, k), getattr(eager, k)), k


def test_free_running_solve_is_as_exploitable_as_the_reference():
    """Without the state sync, in float32: ties may break differently, the quality
    of the solution may not."""
    new, ref = _pair("river", SolverConfig())
    new.solve(80)
    ref.solve(80)
    a, b = new.exploitability(), ref.exploitability()
    assert abs(a["exploitability"] - b["exploitability"]) < 1e-3 * a["pot"]
    assert a["exploitability"] < 0.02 * a["pot"]


def test_set_strategy_changes_exactly_the_given_decisions():
    new, _ = _pair("river", SolverConfig(dtype="float64"))
    new.solve(5)
    before = new.sigma
    ids = torch.tensor([0, new.Dn - 1])
    want = torch.rand(2, new.A, NUM_COMBOS, dtype=torch.float64) * new.legal[ids][:, :, None]
    new.set_strategy(ids, want)
    assert torch.equal(new.strategy_at(ids), want)
    after = new.sigma
    keep = torch.ones(new.Dn, dtype=torch.bool)
    keep[ids] = False
    assert torch.equal(after[ids], want) and torch.equal(after[keep], before[keep])


@pytest.mark.parametrize("rows", [1, 7, 2048])
def test_layout_covers_every_edge_once(rows):
    tree, board = _tree(**CASES["turn, chance cards"])
    solver = RangeSolver(tree, _ranges(board), SolverConfig(segment_rows=rows))
    lay = solver.layout
    assert torch.equal(lay.order.sort().values, torch.arange(tree.num_nodes))
    assert torch.equal(lay.row[lay.order], torch.arange(tree.num_nodes))
    next_row = 1  # the root has row 0
    for g in lay.segments:
        assert g.s == next_row and g.e - g.s == g.m * g.k and g.e - g.s <= max(rows, g.k)
        next_row = g.e
        kids = lay.order[g.s : g.e].view(g.m, g.k)
        parents = lay.order[g.par]
        assert torch.equal(tree.parent[kids], parents[:, None].expand(-1, g.k))
        assert bool((tree.num_children[parents] == g.k).all())
        assert bool((tree.depth[kids] == g.depth).all())
        assert (g.p == CHANCE_GROUP) == bool((tree.kind[parents] == CHANCE).all())
    assert next_row == tree.num_nodes


@pytest.mark.parametrize(
    "name", ["river", "turn, chance cards", "turn, sampled chance cards", "turn, net leaves"]
)
@pytest.mark.parametrize("mode", ["dense", "runouts"])
def test_hand_matrix_gives_the_values_against_any_range(name, mode):
    """One table of hand against hand replaces a value pass per opponent range."""
    new, _ = _pair(name, SolverConfig(dtype="float64", allin_mode=mode))
    new.solve(4)
    if len(new.terminals.value_ids):
        new.terminals.value_leaves = freeze_leaves(new)
    U = new.hand_matrix()
    for seed in (1, 2):
        root = _ranges(new.tree.boards[0], seed)
        scale = float(U.abs().max()) * NUM_COMBOS
        for p, got in ((0, U @ root[1]), (1, -(root[0] @ U))):
            want = new.values(p, root=root)[0][0] * new.board_valid_root
            assert float((got - want).abs().max()) < 1e-10 * scale, p


def test_class_values_match_a_value_pass_per_class():
    new, _ = _pair("flop, net leaves behind chance cards", SolverConfig(dtype="float64"))
    new.solve(4)
    W = class_values(new)  # freezes the leaves
    M = class_matrix(dtype=torch.float64) * new.board_valid_root
    for k in (0, 12, 40, 168):
        for p in (0, 1):
            root = new.ranges.clone()
            root[1 - p] = M[k]
            want = new.values(p, root=root)[0][0] * new.board_valid_root
            assert _close(W[p, k], want, 1e-10), (p, k)
