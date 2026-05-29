"""Regression + behavior tests for the additive `weights_override` kwarg.

The first test pins down the non-negotiable invariant: passing
`weights_override=None` (the default) must produce byte-identical output to
omitting the kwarg entirely. A regression here breaks live decisions.
"""

from __future__ import annotations

import pytest
from src.scoring.decision_engine import compute_decision

from tests.scoring.fixtures import build_minimal_sources


@pytest.mark.asyncio
async def test_weights_override_none_is_identical() -> None:
    fred, yfin, oi = build_minimal_sources(ticker="MSFT")
    dec_a, raw_a, _ = await compute_decision(
        "MSFT", fred=fred, yfin=yfin, openinsider=oi, persist=False
    )

    fred2, yfin2, oi2 = build_minimal_sources(ticker="MSFT")
    dec_b, raw_b, _ = await compute_decision(
        "MSFT",
        fred=fred2,
        yfin=yfin2,
        openinsider=oi2,
        persist=False,
        weights_override=None,
    )

    assert dec_a.total_score == dec_b.total_score
    assert dec_a.action == dec_b.action
    assert dec_a.confidence == dec_b.confidence
    assert raw_a == raw_b
