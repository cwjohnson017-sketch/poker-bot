"""Early stopping: published boundaries, error rates on heavy-tailed results, and
Gate 1's verdicts."""

from __future__ import annotations

import numpy as np
import pytest

from pokerbot.eval.sequential import (
    MARGIN,
    StoppingRule,
    critical_values,
    describe,
    judge,
)

BB = 100
SD = 930.0  # chips per deal: 4,650 mbb/hand, October 2026's spread against `population`


def _chips(mbb: float) -> float:
    return mbb * 2 * BB / 1000


def _deals(n: int, mbb: float, seed: int = 0, sd: float = SD) -> np.ndarray:
    """``n`` deals with exactly this mean and spread."""
    x = np.random.default_rng(seed).standard_normal(n)
    return (x - x.mean()) / x.std() * sd + _chips(mbb)


def test_boundaries_match_the_published_tables():
    # Jennison & Turnbull (2000), two-sided 5%: O'Brien-Fleming, Pocock, no early look
    four = (0.25, 0.5, 0.75, 1.0)
    assert critical_values(four, shape=0.0) == pytest.approx([4.049, 2.863, 2.337, 2.024], abs=2e-3)
    assert critical_values(four, shape=0.5) == pytest.approx([2.361] * 4, abs=2e-3)
    ten = tuple(k / 10 for k in range(1, 11))
    assert critical_values(ten, shape=0.5)[0] == pytest.approx(2.555, abs=2e-3)
    assert critical_values((1.0,)) == pytest.approx([1.960], abs=1e-3)
    with pytest.raises(ValueError, match="ending at 1"):
        critical_values((0.5, 0.9))


def test_looks_are_whole_chunks_after_enough_deals():
    assert StoppingRule(10_000).look_deals(250) == tuple(range(1000, 10_001, 1000))
    # every 400 deals, rounded up to chunks of 300
    assert StoppingRule(4000).look_deals(300) == (1200, 1800, 2100, 2400, 3000, 3300, 3600, 4000)
    assert StoppingRule(600).look_deals(50) == (600,)  # too short to look early
    assert StoppingRule(10_000, looks=1).widths() == pytest.approx({10_000: 1.960}, abs=1e-3)


def test_wrong_verdicts_stay_rare_on_heavy_tailed_results():
    """2,000 matches of 10 looks. Most deals are small, a few are stacks: excess kurtosis
    near 50, like the worst real pairing."""
    rng = np.random.default_rng(1)
    widths = np.array(list(StoppingRule(10_000).widths().values()))
    big = rng.random((200, 10_000)) < 0.03
    wrong = naive = 0
    n = np.arange(1, 11) * 1000
    for _ in range(10):
        x = rng.standard_normal((200, 10_000)) * np.where(big, 5.0, 0.4)
        rng.shuffle(big, axis=1)
        s = x.cumsum(1)[:, n - 1]
        q = (x * x).cumsum(1)[:, n - 1]
        z = np.abs(s / n) / np.sqrt((q / n - (s / n) ** 2) / n)
        wrong += int((z > widths).any(1).sum())
        naive += int((z > 1.96).any(1).sum())
    assert wrong / 2000 < 0.065  # 5% and three standard errors
    assert naive / 2000 > 0.15  # what looking at a plain 95% interval would do


def test_judge_only_at_looks_and_stops_when_the_verdict_is_clear():
    rule = StoppingRule(10_000)

    def v(n, margin, gap):
        x = _deals(n, margin)
        return judge(x, x - _deals(n, gap, seed=1), rule, BB, 250)

    assert v(1250, 400, 0) is None
    # clearly behind the reference: the first look ends it, whatever the margin
    fail = v(1000, 400, -800)
    assert fail["stop"] and fail["passed"] is False and fail["keeps_up"] == "no"
    assert "FAIL after 2,000 of 20,000 hands" in describe(fail, rule)
    assert "800 mbb/hand less than the reference (allowed: 100)" in describe(fail, rule)
    # clearly losing
    lost = v(1000, -900, 300)
    assert lost["stop"] and lost["passed"] is False and lost["wins"] == "no"
    assert "loses 900" in describe(lost, rule)
    # both shown: a pass, early
    ok = v(3000, 500, 200)
    assert ok["stop"] and ok["passed"] and ok["wins"] == ok["keeps_up"] == "yes"
    assert "PASS after 6,000" in describe(ok, rule) and "200 more" in describe(ok, rule)
    # wins, but the difference is still open: go on
    more = v(1000, 900, -50)
    assert more["wins"] == "yes" and more["keeps_up"] == "open" and not more["stop"]
    assert more["passed"] is None and describe(more, rule).startswith("open")


@pytest.mark.parametrize(("gap", "passed"), [(-70, True), (-130, False)])
def test_full_sample_always_has_a_verdict(gap, passed):
    """Still open at the end: the best estimate decides, and it is called close."""
    assert MARGIN == 100
    rule = StoppingRule(10_000)
    x = _deals(10_000, 400)
    v = judge(x, x - _deals(10_000, gap, seed=1), rule, BB)
    assert v["stop"] and v["close"] and v["keeps_up"] == "open" and v["passed"] is passed
    assert describe(v, rule).endswith("a close call")
    # the margin itself has to be shown, not estimated
    y = _deals(10_000, 40)
    v = judge(y, y, rule, BB)
    assert v["wins"] == "open" and v["passed"] is False and "not shown to win" in describe(v, rule)
    # without a reference only the margin counts
    v = judge(x, None, rule, BB)
    assert v["passed"] and "keeps_up" not in v
    with pytest.raises(ValueError, match="deals"):
        judge(x, x[:-1], rule, BB)
