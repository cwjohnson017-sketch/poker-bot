"""``EngineSearchAgent``: real-time search in the Rust engine.

The agent plays the tabular blueprint before the flop. From the flop on it
solves the rest of the hand at every decision with ``poker_engine.Searcher``
(``engine/src/subgame.rs``): the real pot, stacks and board, both players'
whole ranges, every hand on its own on the current street, and no depth limit.
It needs a blueprint from ``scripts/train_mccfr.py``, which provides the
preflop ranges, the card buckets for later streets and the starting point of
each solve.

The searcher never sees our hole cards. It returns the strategy of our range,
from which the agent takes the row of the hand it holds. That is what keeps
the ranges it carries from street to street consistent with how it plays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..agents.base import BaseAgent
from .config import SearchConfig, search_config


class EngineSearchAgent(BaseAgent):
    name = "search"

    def __init__(
        self,
        path: str | Path,
        config: SearchConfig | dict | str | Path | None = None,
        name: str | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__(name)
        import poker_engine as pe

        from ..blueprint.mccfr import BlueprintAgent

        self._pe = pe
        self.cfg = (
            config if isinstance(config, SearchConfig) else search_config(config, **overrides)
        )
        self.blueprint = BlueprintAgent(path)
        self.default_game = self.blueprint.default_game
        ec = self.cfg.engine
        self.searcher = pe.Searcher(
            self.blueprint.strategy,
            seconds=[self.cfg.budget(s) for s in (1, 2, 3)],
            threads=ec.threads or 0,
            warm_start=[float(ec.warm_start[s]) for s in ("flop", "turn", "river")],
            max_river_iterations=ec.max_river_iterations,
            range_mix=ec.range_mix,
            seed=self.cfg.seed,
        )
        self.last_stats: dict = {}
        self.stats: list[dict] = []

    # -- Agent protocol -----------------------------------------------------

    def new_hand(self, seat: int, config: Any) -> None:
        super().new_hand(seat, config)
        self.blueprint.new_hand(seat, config)
        self.searcher.new_hand()

    def observe_end(self, state: Any) -> None:
        self.blueprint.observe_end(state)
        self.searcher.new_hand()

    def act(self, state: Any, seat: int, rng: np.random.Generator) -> Any:
        if int(state.street) == 0:
            return self.blueprint.act(state, seat, rng)
        try:
            return self._search(state, seat, rng)
        except Exception:
            if not self.cfg.fallback_on_error:
                raise
            self._record({"fallback": True, "street": int(state.street)})
            return self.blueprint.act(state, seat, rng)

    # -- helpers ------------------------------------------------------------

    def _record(self, stats: dict) -> None:
        self.last_stats = stats
        self.stats.append(stats)

    def _betting(self, state: Any) -> Any:
        """The betting of ``state`` on a dummy deck, as an engine state."""
        pe = self._pe
        cfg = getattr(state, "config", None) or self.config
        s = pe.GameState.new_hand(
            pe.GameConfig(
                num_players=int(cfg.num_players),
                stacks=[int(x) for x in cfg.stacks],
                small_blind=int(cfg.small_blind),
                big_blind=int(cfg.big_blind),
                ante=int(getattr(cfg, "ante", 0)),
            ),
            int(state.button),
            list(range(52)),
        )
        for _street, _player, a in state.history:
            s.apply(pe.action_from(int(a.kind), int(a.amount)))
        return s

    def _search(self, state: Any, seat: int, rng: np.random.Generator) -> Any:
        board = [int(c) for c in state.board]
        hole = [int(c) for c in state.hole_cards(seat)]
        actions, rows, info = self.searcher.decide(self._betting(state), board, [hole])
        p = np.asarray(rows[0], dtype=np.float64)
        self._record({**info, "total_seconds": info["seconds"]})
        return actions[int(rng.choice(len(p), p=p / p.sum()))]
