"""The Rust search agent (``search:blueprint:<file>``): legal play in real
matches, off the blueprint's betting tree and stack depth included."""

from __future__ import annotations

import numpy as np
import pytest

from pokerbot.agents import RandomAgent, make_agent
from pokerbot.eval.match import run_match
from pokerbot.search import SearchAgent, search_config
from pokerbot.search.config import EngineConfig

pe = pytest.importorskip("poker_engine")
if not hasattr(pe, "Searcher"):  # pragma: no cover - depends on the build
    pytest.skip("poker_engine without the searcher", allow_module_level=True)

from pokerbot.search.engine_agent import EngineSearchAgent  # noqa: E402

FAST = {"time_budget": 0.01, "fallback_on_error": False, "engine": {"threads": 2}}


@pytest.fixture(scope="module")
def strategy(tmp_path_factory):
    """A small 20bb blueprint. The trainer stays alive so that the agents
    share its card buckets instead of computing them again."""
    street = ["fold", "check_call", ("raise", 1.0), "allin"]
    t = pe.RangeTrainer(
        {
            "game": {"stacks": 2000},
            "actions": {"streets": [street] * 4, "max_raises": 2},
            "cards": {"buckets": [169, 5, 5, 8], "hs_samples": 8},
        },
        4,
    )
    t.run(1000, 4)
    path = tmp_path_factory.mktemp("engine_agent") / "strategy.bin"
    t.export_strategy(str(path))
    yield str(path)
    del t


def game(stack: int, engine=pe):
    return engine.GameConfig(num_players=2, stacks=[stack] * 2, small_blind=50, big_blind=100)


def test_tabular_blueprints_get_the_engine_search(strategy):
    a = make_agent(f"search:blueprint:{strategy}", config=FAST)
    assert isinstance(a, EngineSearchAgent) and a.name == f"search:blueprint:{strategy}"
    assert a.default_game["stacks"] == [2000, 2000]
    assert isinstance(make_agent("search:uniform", config=FAST), SearchAgent)
    torch = make_agent(f"search:blueprint:{strategy}", config={**FAST, "backend": "torch"})
    assert isinstance(torch, SearchAgent)
    with pytest.raises(ValueError, match="tabular"):
        make_agent("search:uniform", config={**FAST, "backend": "engine"})
    with pytest.raises(ValueError, match="strategy file"):
        make_agent("search:blueprint:", config=FAST)


@pytest.mark.parametrize("stack", [2000, 5000])
@pytest.mark.parametrize("engine", ["rust", "reference"])
def test_plays_legal_hands_against_odd_bet_sizes(strategy, stack, engine, monkeypatch):
    """RandomAgent bets arbitrary amounts, so most hands leave the tree."""
    from pokerbot.engine_select import get_engine

    monkeypatch.setenv("POKERBOT_ENGINE", engine)
    mod = get_engine(engine)
    agent = make_agent(f"search:blueprint:{strategy}", config=FAST)
    res = run_match([agent, RandomAgent()], game(stack, mod), num_hands=60, seed=3, engine=mod)
    assert res.hands == 60 and int(res.seat_payoffs.sum()) == 0
    assert len(agent.stats) > 20 and not any(s.get("fallback") for s in agent.stats)
    assert {s["street"] for s in agent.stats} == {1, 2, 3}
    assert all(s["iterations"] > 0 for s in agent.stats)


def test_strategy_depends_on_public_information_only(strategy):
    """One call answers for every hand, and what we hold changes nothing."""
    check = pe.Action.check_call()
    s = pe.GameState.new_hand(game(2000), 0, list(range(52)))
    for _ in range(6):
        s = s.child(check)
    board = [48, 45, 22, 3, 30]
    searcher = pe.Searcher(
        pe.BlueprintStrategy(strategy), [60.0] * 3, threads=1, max_river_iterations=50
    )
    holes = [[51, 50], [0, 1], [20, 24]]
    actions, rows, info = searcher.decide(s, board, holes)
    assert [a.kind for a in actions][0] == 1 and len(rows) == 3
    assert info["iterations"] == 50 and info["street"] == 3 and not info["reused"]
    np.testing.assert_allclose(np.sum(rows, 1), 1.0, atol=1e-4)
    for h, want in zip(holes, rows, strict=True):
        searcher.new_hand()
        assert searcher.decide(s, board, [h])[1] == [want]
    with pytest.raises(ValueError):
        searcher.decide(s, board, [[48, 1]])  # a card of the board
    with pytest.raises(ValueError):
        searcher.decide(s, board[:4], holes)


def test_rows_belong_to_the_hands_asked_for(strategy):
    """Facing an all-in on the river: the nuts call, seven-high folds."""
    from pokerbot.env.cards import card_from_str

    c = {
        n: card_from_str(n)
        for n in ["As", "Ks", "Qs", "2d", "3h", "Js", "Ts", "7c", "4d", "Jh", "Tc"]
    }
    s = pe.GameState.new_hand(game(2000), 0, list(range(52)))
    for _ in range(6):
        s = s.child(pe.Action.check_call())
    s = s.child(pe.Action.raise_to(1900))
    searcher = pe.Searcher(pe.BlueprintStrategy(strategy), [60.0] * 3, max_river_iterations=300)
    board = [c[x] for x in ("As", "Ks", "Qs", "2d", "3h")]
    holes = [[c["Js"], c["Ts"]], [c["7c"], c["4d"]], [c["Jh"], c["Tc"]]]
    actions, rows, _ = searcher.decide(s, board, holes)
    assert [a.kind for a in actions] == [0, 1]  # fold or call
    assert rows[0][1] > 0.99  # royal flush
    assert rows[1][0] > 0.99  # seven high
    assert rows[2][1] > 0.5  # a straight


def test_known_bets_continue_the_solve_and_odd_ones_rebuild_it(strategy):
    check, raise_to = pe.Action.check_call(), pe.Action.raise_to
    s = pe.GameState.new_hand(game(2000), 0, list(range(52)))
    s = s.child(check).child(check)  # a limped pot of 200; the big blind acts first
    searcher = pe.Searcher(pe.BlueprintStrategy(strategy), [0.02] * 3, threads=2)
    board, hole = [48, 45, 22], [[0, 1]]
    first = searcher.decide(s, board, hole)[2]
    # Checked to a pot-sized bet, which is in the tree.
    known = searcher.decide(s.child(check).child(raise_to(200)), board, hole)[2]
    assert not first["reused"] and known["reused"]
    assert known["iterations"] > first["iterations"] and known["decisions"] == first["decisions"]
    searcher.new_hand()
    searcher.decide(s, board, hole)
    odd = searcher.decide(s.child(check).child(raise_to(137)), board, hole)[2]
    assert not odd["reused"] and odd["decisions"] > first["decisions"]


def test_unknown_bet_sizes_get_a_real_answer(strategy):
    """A solution that never makes the observed bet must still have worked out
    the reply to it. It used to stay uniform: aces folded a quarter of the
    time and junk went all-in as often."""
    from pokerbot.env.cards import card_from_str

    cards = {n: card_from_str(n) for n in ["Ah", "Kd", "7c", "2s", "As", "Ac", "4d", "3d"]}
    s = pe.GameState.new_hand(game(2000), 0, list(range(52)))
    for _ in range(4):
        s = s.child(pe.Action.check_call())
    searcher = pe.Searcher(pe.BlueprintStrategy(strategy), [0.05] * 3, threads=1)
    board = [cards[c] for c in ("Ah", "Kd", "7c", "2s")]
    holes = [[cards["As"], cards["Ac"]], [cards["4d"], cards["3d"]]]
    actions, (aces, junk), _ = searcher.decide(s.child(pe.Action.raise_to(137)), board, holes)
    assert actions[0].kind == 0 and aces[0] < 0.02
    assert actions[-1].amount == 1900 and junk[-1] < 0.15


def test_falls_back_to_the_blueprint_on_errors(strategy, monkeypatch):
    agent = make_agent(f"search:blueprint:{strategy}", config={**FAST, "fallback_on_error": True})

    class Broken:
        def new_hand(self):
            pass

        def decide(self, *_args):
            raise ValueError("broken")

    monkeypatch.setattr(agent, "searcher", Broken())
    res = run_match([agent, RandomAgent()], game(2000), num_hands=20, seed=1, engine=pe)
    assert res.hands == 20 and agent.stats and all(s["fallback"] for s in agent.stats)


def test_engine_config():
    c = search_config({"engine": {"threads": 3, "warm_start": {"turn": 5}}})
    assert c.backend == "auto" and c.engine.threads == 3
    assert c.engine.warm_start == {**EngineConfig().warm_start, "turn": 5}
    assert search_config(None).engine == EngineConfig()  # the YAML repeats the defaults
    for bad in ({"backend": "x"}, {"engine": {"warm_start": {"preflop": 1}}}, {"engine": {"x": 1}}):
        with pytest.raises(ValueError):
            search_config(bad)
