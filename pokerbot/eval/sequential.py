"""Stopping a match early, with valid error rates.

Looking at the 95% interval again and again and stopping when it leaves zero is wrong:
over ten looks a match between equal bots "ends" with a winner about one time in five.
A :class:`StoppingRule` fixes the looks before the first hand and widens the interval at
each of them, so that over **all** looks together it misses the true value with
probability ``alpha`` (a group-sequential design).

* **Looks** are at equal steps of the full sample. The first ones demand more: with
  ``t`` the share of the sample played, the interval's half-width in standard errors is
  ``c * t ** (shape - 1/2)`` (Wang & Tsiatis 1987). ``shape`` 0 is O'Brien-Fleming (very
  hard to stop early, full power at the end), 1/2 is Pocock (the same width at every
  look); the default 1/4 is in between.
* ``c`` comes from the exact distribution of a random walk crossing the boundary
  (:func:`critical_values`), for normally distributed means. A look has at least 1,000
  duplicate deals, where that is close; ``tests/eval/test_sequential.py`` checks the
  error rates on heavy-tailed results like a match's.

:func:`judge` turns the results against one opponent into Gate 1's verdict (``docs/
roadmap.md``, section 4): the agent must **win**, and must win **at most
``MARGIN`` mbb/hand less than the reference** does on the same deals.

**Why 100 mbb/hand.** It is the line the gate drew before it had a number. The rule was
"not significantly less than the reference" over 20,000 hands. The interval of the
difference then has a half-width of 90, 91 and 98 mbb/hand against ``regular``,
``population`` and ``min_raiser``, so a bot measured about that far behind failed.
Against the wild archetypes the half-width is 170 to 280, and the same rule let a bot
get away with that much. 100 keeps the bar where it was against ordinary opponents and
applies it to all. It is also where both mistakes are rare. Against those three, over
20,000 hands with ten looks (simulated from the spreads of October 2026's runs):

=====================  ================================  ===================================
allowed gap, mbb/hand  a bot as good as the reference    a bot 200 behind (the median online
                       passes                            player's whole loss rate) passes
=====================  ================================  ===================================
50                     85%                               0%
**100**                98%                               2%
150                    100%                              14%
200                    100%                              49%
=====================  ================================  ===================================
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np

MARGIN = 100.0  # mbb/hand the agent may win less than the reference
MIN_LOOK = 1000  # deals before the first look


@lru_cache(maxsize=64)
def critical_values(
    shares: tuple[float, ...], alpha: float = 0.05, shape: float = 0.25
) -> tuple[float, ...]:
    """The half-width, in standard errors, of the interval at each look, for looks
    after these ``shares`` of the full sample (increasing, the last one 1)."""
    t = np.asarray(shares, dtype=np.float64)
    if not len(t) or abs(t[-1] - 1) > 1e-9 or bool((np.diff(t, prepend=0.0) <= 0).any()):
        raise ValueError(f"looks must be increasing shares ending at 1, got {shares}")

    def crossing(c: float) -> float:
        """P(the walk leaves the boundary at some look), by integrating its density
        over the region it has not left (Armitage, McPherson & Rowe 1969)."""
        bound = c * t**shape  # of the walk itself: z * sqrt(t)
        x = np.linspace(-bound[0], bound[0], 401)
        f = np.exp(-(x**2) / (2 * t[0])) / math.sqrt(2 * math.pi * t[0])
        for k in range(1, len(t)):
            dt = t[k] - t[k - 1]
            y = np.linspace(-bound[k], bound[k], 401)
            step = np.exp(-((y[:, None] - x[None, :]) ** 2) / (2 * dt))
            f = np.trapezoid(step * f, x, axis=1) / math.sqrt(2 * math.pi * dt)
            x = y
        return 1.0 - float(np.trapezoid(f, x))

    lo, hi = 1.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if crossing(mid) > alpha else (lo, mid)
    return tuple(float(z) for z in hi * t ** (shape - 0.5))


@dataclass(frozen=True)
class StoppingRule:
    """When a match may stop and what counts as shown. Fix it before the first hand."""

    deals: int  # the full sample
    looks: int = 10  # at most: none before MIN_LOOK deals
    margin: float = MARGIN  # mbb/hand
    alpha: float = 0.05
    shape: float = 0.25

    def __post_init__(self) -> None:
        if self.deals < 1 or self.looks < 1 or self.margin < 0 or not 0 < self.alpha < 1:
            raise ValueError(f"bad stopping rule {self}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def look_deals(self, chunk: int = 1) -> tuple[int, ...]:
        """Deals played at each look, on whole chunks; the last is the full sample."""
        at = set()
        for k in range(1, self.looks):
            n = math.ceil(self.deals * k / self.looks / chunk) * chunk
            if MIN_LOOK <= n < self.deals:
                at.add(n)
        return (*sorted(at), self.deals)

    def widths(self, chunk: int = 1) -> dict[int, float]:
        """``{deals played: half-width of the interval in standard errors}``."""
        n = self.look_deals(chunk)
        shares = tuple(x / self.deals for x in n)
        return dict(zip(n, critical_values(shares, self.alpha, self.shape), strict=True))


def _interval(x: np.ndarray, z: float, scale: float) -> dict[str, float]:
    mean = float(x.mean()) * scale
    se = float(x.std(ddof=1)) / math.sqrt(len(x)) * scale if len(x) > 1 else math.inf
    return {"mbb": mean, "low": mean - z * se, "high": mean + z * se}


def judge(
    agent: Sequence[float],
    reference: Sequence[float] | None,
    rule: StoppingRule,
    big_blind: int,
    chunk: int = 1,
) -> dict[str, Any] | None:
    """Gate 1's verdict on one opponent after the deals played so far, or ``None`` when
    this is not a look. ``agent`` and ``reference`` hold their chips per duplicate deal
    (two hands), on the same deals.

    ``wins`` and ``keeps_up`` are each ``"yes"`` / ``"no"`` once shown, else ``"open"``:

    * **wins**: the interval of the agent's margin is above / below 0;
    * **keeps_up**: the interval of agent - reference is above / below ``-rule.margin``.

    ``stop`` is true when nothing more can change the verdict: one of them is ``"no"``,
    both are ``"yes"``, or the sample is complete. ``passed`` is then the verdict. At the
    end of the sample the agent must have shown that it wins; whether it keeps up goes by
    the best estimate, and ``close`` says that the interval still contains the line."""
    x = np.asarray(agent, dtype=np.float64)
    n = len(x)
    z = rule.widths(chunk).get(n)
    if z is None:
        return None
    scale = 1000.0 / (2 * big_blind)

    def side(iv: dict[str, float], line: float) -> str:
        return "yes" if iv["low"] > line else "no" if iv["high"] < line else "open"

    margin = _interval(x, z, scale)
    out: dict[str, Any] = {"deals": n, "z": z, "margin": margin, "wins": side(margin, 0.0)}
    checks = [out["wins"]]
    if reference is not None:
        y = np.asarray(reference, dtype=np.float64)
        if len(y) != n:
            raise ValueError(f"{n} deals of the agent but {len(y)} of the reference")
        out["difference"] = _interval(x - y, z, scale)
        out["keeps_up"] = side(out["difference"], -rule.margin)
        checks.append(out["keeps_up"])
    full = n == rule.deals
    out["stop"] = full or "no" in checks or all(c == "yes" for c in checks)
    out["close"] = False
    out["passed"] = None
    if out["stop"]:
        keeps_up = out.get("keeps_up", "yes")
        if keeps_up == "open" and "no" not in checks:
            out["close"] = True
            keeps_up = "yes" if out["difference"]["mbb"] >= -rule.margin else "no"
        out["passed"] = out["wins"] == "yes" and keeps_up == "yes"
    return out


def describe(v: dict[str, Any], rule: StoppingRule) -> str:
    """The verdict in words."""
    hands = f"after {2 * v['deals']:,} of {2 * rule.deals:,} hands"
    if not v["stop"]:
        return f"open {hands}"
    if v["passed"]:
        why = f"wins {v['margin']['mbb']:.0f} mbb/hand"
        if "difference" in v:
            d = v["difference"]["mbb"]
            why += f", {abs(d):.0f} {'more' if d >= 0 else 'less'} than the reference"
    elif v["wins"] == "no":
        why = f"loses {-v['margin']['mbb']:.0f} mbb/hand"
    elif v.get("keeps_up") == "no" or (v["close"] and v["difference"]["mbb"] < -rule.margin):
        why = (
            f"wins {-v['difference']['mbb']:.0f} mbb/hand less than the reference "
            f"(allowed: {rule.margin:.0f})"
        )
    else:
        why = "not shown to win"
    close = ", a close call" if v["close"] else ""
    return f"{'PASS' if v['passed'] else 'FAIL'} {hands}: {why}{close}"


__all__ = ["MARGIN", "MIN_LOOK", "StoppingRule", "critical_values", "describe", "judge"]
