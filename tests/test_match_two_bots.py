"""scripts/match_two_bots.py: the checks before a match, a stopped and continued
match, and what the verdict says."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys

import pytest
import yaml

from pokerbot.config import REPO_ROOT

TORCH_SEARCH = {  # a tiny torch search in the neural bot's place
    "backend": "torch",
    "device": "cpu",
    "time_budget": 0.02,
    "min_iterations": 2,
    "tree": {"max_nodes": 1500, "chance_cards": 3, "max_raises": 2},
    "solver": {"iterations": 4, "max_runouts": 6},
    "leaf": {"rollouts": 1, "max_total_rollouts": 64},
    "gadget": {"rollouts": 8},
}


@pytest.fixture(scope="module")
def script():
    scripts = str(REPO_ROOT / "scripts")
    sys.path.insert(0, scripts)
    try:
        spec = importlib.util.spec_from_file_location(
            "match_two_bots", f"{scripts}/match_two_bots.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(scripts)
    return module


def test_verdict_only_names_a_winner_the_data_supports(script):
    assert "NEURAL BOT is stronger" in script.verdict(20, 180, 100, 4000)
    won = script.verdict(-180, -20, -100, 4000)
    assert "CPU-ONLY BOT is stronger" in won and "wins 100 mbb/hand" in won
    assert "between 20 and 180" in won
    open_ = script.verdict(-50, 150, 50, 4000)
    assert open_.startswith("Not decided") and "--hands 16000" in open_


def test_missing_files_are_all_named(script, tmp_path, monkeypatch, capsys):
    """The production config on a machine without its files."""
    (tmp_path / "configs").mkdir()
    for name in ("match_search_vn.yaml", "search_value_net.yaml"):
        shutil.copy(REPO_ROOT / "configs" / name, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    assert script.main([]) == 2
    err = capsys.readouterr().err
    assert "runs/preflop/preflop_r15.pt does not exist" in err
    assert "turn_v5x.pt does not exist" in err and "river_v4rx.pt does not exist" in err
    assert "runs/trained-bot/strategy.bin" in err
    assert not (tmp_path / "runs").exists()


def test_match_stops_continues_and_keeps_its_settings(script, tmp_path, monkeypatch, capsys):
    pe = pytest.importorskip("poker_engine")
    if not hasattr(pe, "Searcher"):  # pragma: no cover - depends on the build
        pytest.skip("poker_engine without the searcher")
    street = ["fold", "check_call", ("raise", 1.0), "allin"]
    t = pe.RangeTrainer(
        {
            "game": {"stacks": 1000},
            "actions": {"streets": [street] * 4, "max_raises": 2},
            "cards": {"buckets": [169, 5, 5, 8], "hs_samples": 8},
        },
        4,
    )
    t.run(300, 4)
    t.export_strategy(str(tmp_path / "strategy.bin"))
    (tmp_path / "search.yaml").write_text(yaml.safe_dump({"search": TORCH_SEARCH}))
    config = tmp_path / "match.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "game": {"stacks": [1000, 1000], "small_blind": 50, "big_blind": 100},
                "match": {"a": "search:uniform"},
                "agents": {"search": {"config": str(tmp_path / "search.yaml")}},
            }
        )
    )
    out = tmp_path / "out" / "match.json"
    cpu_bot = str(tmp_path / "strategy.bin")
    args = ["--config", str(config), "--cpu-bot", cpu_bot, "--chunk", "4", "--out", str(out)]

    real, calls = script.play_chunk, []

    def stop_in_second_chunk(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(script, "play_chunk", stop_in_second_chunk)
    assert script.main([*args, "--hands", "12"]) == 130
    first = json.loads(out.read_text())
    assert len(first["chunks"]) == 1
    monkeypatch.setattr(script, "play_chunk", real)
    capsys.readouterr()

    # Another number of hands is another match.
    assert script.main([*args, "--hands", "40"]) == 2
    assert "other settings" in capsys.readouterr().err and json.loads(out.read_text()) == first

    assert script.main([*args, "--hands", "12"]) == 0
    text = capsys.readouterr().out
    data = json.loads(out.read_text())
    assert data["chunks"][0] == first["chunks"][0] and len(data["chunks"]) == 3
    assert [c["seed"] for c in data["chunks"]] == [0, 1, 2]
    assert sum(len(c["a"]) for c in data["chunks"]) == 6  # 12 hands, 6 deals
    assert "not a verdict" in text and "12 hands" in text
    # Both bots searched, with the same thinking time.
    for key in ("search_stats", "b_search_stats"):
        stats = [s for c in data["chunks"] for s in c[key]]
        assert stats and not any(s.get("fallback") for s in stats)

    # A finished match only reports.
    monkeypatch.setattr(script, "play_chunk", None)
    assert script.main([*args, "--hands", "12"]) == 0
