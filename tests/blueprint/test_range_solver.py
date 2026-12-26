"""Range-based solver: same game and files as the external-sampling solver."""

import json

import numpy as np
import poker_engine as pe
import pytest
from mccfr_helpers import TINY_BUCKETS, TINY_HS_SAMPLES, tiny_config

from pokerbot.agents import AlwaysCallAgent
from pokerbot.blueprint.mccfr import BlueprintAgent, decode_key
from pokerbot.blueprint.mccfr.br import best_response
from pokerbot.blueprint.mccfr.train import train
from pokerbot.eval import run_duplicate_match

THREADS = 4


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """The tiny game trained with the range solver: 4k then 40k iterations."""
    out = tmp_path_factory.mktemp("range")
    t = pe.RangeTrainer(tiny_config(), THREADS)
    t.run(500, THREADS)
    t.export_strategy(str(out / "early.bin"))
    t.run(19_500, THREADS)
    t.export_strategy(str(out / "late.bin"))
    return {"trainer": t, "early": str(out / "early.bin"), "late": str(out / "late.bin")}


def exploitability(path: str) -> float:
    """Best response computed by ``br.py``, which shares no code with the solver."""
    bp = pe.BlueprintStrategy(path)
    cards = pe.CardAbstraction(TINY_BUCKETS, TINY_HS_SAMPLES)
    r = best_response(bp.lookup, bp.game_config, bp.action_abstraction(), cards, 12000, seed=0)
    return r.exploitability


def test_exploitability_falls_to_the_reference_level(trained):
    early, late = exploitability(trained["early"]), exploitability(trained["late"])
    # External sampling measures ~1.75 (uniform) and ~0.12 after 120k iterations.
    assert late < early
    assert late < 0.13


def test_compact_strategy_file(trained):
    bp = pe.BlueprintStrategy(trained["late"])
    keys = bp.keys()
    assert len(keys) == len(bp) > 1000 and keys == sorted(set(keys), key=keys.index)
    t = trained["trainer"]
    rng = np.random.default_rng(0)
    streets = set()
    for i in rng.choice(len(keys), 200, replace=False):
        street, bucket, _seq = decode_key(keys[int(i)])
        streets.add(street)
        assert 0 <= bucket < TINY_BUCKETS[street]
        probs = np.array(bp.lookup(keys[int(i)]))
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)
        _regrets, sums = t.lookup(keys[int(i)])
        if sum(sums) > 0:
            np.testing.assert_allclose(probs, np.array(sums) / sum(sums), atol=0.02)
    assert streets == {0, 1, 2, 3}
    assert bp.lookup(pe.make_infoset_key(0, 0, [15, 15])) is None
    root = pe.make_infoset_key(0, 0, [])
    assert bp.lookup(root) is not None
    assert bp.lookup(pe.make_infoset_key(1, 0, [])) is None  # the root is preflop


def test_agent_plays_the_compact_file(trained):
    agent = BlueprintAgent(trained["late"])
    game = trained["trainer"].game_config
    res = run_duplicate_match(agent, AlwaysCallAgent(), game, 400, seed=11, engine=pe)
    assert res.mbb_per_hand > 500 and res.ci[0] > 0, res.summary()
    assert agent.counters["fallback"] == 0


def test_compare_and_best_response_gain(trained):
    early, late = pe.BlueprintStrategy(trained["early"]), pe.BlueprintStrategy(trained["late"])
    mean, se = pe.compare_strategies(late, early, boards=4000, seed=1, threads=THREADS)
    assert mean > 2 * se
    back, se2 = pe.compare_strategies(early, late, boards=4000, seed=2, threads=THREADS)
    assert abs(mean + back) < 5 * (se + se2)
    args = {"iterations": 3000, "boards": 4000, "threads": THREADS}
    weak, strong = (pe.best_response_gain(s, **args)[0] for s in (early, late))
    assert weak > strong > -0.02


def test_card_abstractions_can_be_compared(trained, tmp_path):
    """Same betting tree, other buckets: strategies still play each other."""
    coarse = pe.RangeTrainer(
        tiny_config(cards={"buckets": [2, 2, 2, 2], "hs_samples": TINY_HS_SAMPLES}), THREADS
    )
    coarse.run(4000, THREADS)
    coarse.export_strategy(str(tmp_path / "coarse.bin"))
    fine, coarse = (
        pe.BlueprintStrategy(trained["late"]),
        pe.BlueprintStrategy(str(tmp_path / "coarse.bin")),
    )
    mean, se = pe.compare_strategies(fine, coarse, boards=4000, threads=THREADS)
    assert mean > 3 * se  # eight buckets beat two
    # A responder with finer buckets than its target.
    cards = {"buckets": TINY_BUCKETS, "hs_samples": TINY_HS_SAMPLES}
    gain, se = pe.best_response_gain(coarse, cards, 3000, 4000, threads=THREADS)
    assert gain > 3 * se


def test_strategies_of_different_games_do_not_compare(trained, small_strategy):
    a, b = pe.BlueprintStrategy(trained["late"]), pe.BlueprintStrategy(str(small_strategy))
    with pytest.raises(ValueError, match="different games"):
        pe.compare_strategies(a, b, boards=10)


def test_driver_checkpoint_resume_and_time_budget(tmp_path):
    c = tiny_config()
    streets = ("preflop", "flop", "turn", "river")
    actions = dict(zip(streets, c["actions"]["streets"], strict=True))
    cfg = {
        "game": c["game"],
        "mccfr": {
            "solver": "range",
            "actions": {**actions, "max_raises": c["actions"]["max_raises"]},
            "cards": {"buckets": TINY_BUCKETS, "hs_samples": TINY_HS_SAMPLES},
            "checkpoint": {"path": str(tmp_path / "c.bin"), "interval_seconds": 3600},
            "output": {"strategy": str(tmp_path / "s.bin")},
        },
    }
    lines: list[str] = []
    t, summary = train(cfg, "x.yaml", iterations=400, threads=2, log=lines.append)
    assert isinstance(t, pe.RangeTrainer) and summary["iterations"] == 400
    assert summary["infosets"] == sum(summary["infosets_per_street"])
    assert json.loads(pe.BlueprintStrategy(str(tmp_path / "s.bin")).meta)["config_path"] == "x.yaml"
    assert pe.RangeTrainer.is_checkpoint(str(tmp_path / "c.bin"))
    # The checkpoint picks the solver, whatever the config says.
    cfg["mccfr"]["solver"] = "external"
    t, _ = train(cfg, None, iterations=600, resume=tmp_path / "c.bin", log=lines.append)
    assert isinstance(t, pe.RangeTrainer) and t.iterations == 600
    # A time budget ends the run early.
    t, s = train(cfg, None, 10**9, resume=tmp_path / "c.bin", log=lines.append, max_minutes=0.02)
    assert 600 < t.iterations < 10**9 and s["wall_seconds"] < 20
    cfg["mccfr"]["solver"] = "bogus"
    with pytest.raises(ValueError, match="solver"):
        train(cfg, None, iterations=1, log=lines.append)
