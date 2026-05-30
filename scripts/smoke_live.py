"""Live smoke test — run the deterministic decision pipeline against REAL sources.

No DB writes (`persist=False`, `db=None`) and no Gemini (no `timing_advisor`,
no synthesis). This validates that the real data sources (yfinance, FRED,
OpenInsider, Google Trends, SEC EDGAR) actually return usable data and that
Layers 1-3 + the risk overlay produce a coherent `Decision` end-to-end.

Usage:
    python -m scripts.smoke_live              # defaults to MSFT
    python -m scripts.smoke_live MSFT SPY NU  # specific tickers
"""

from __future__ import annotations

import asyncio
import sys
import time

from src.api.dependencies import (
    get_fred_source,
    get_google_trends_source,
    get_openinsider_source,
    get_sec_edgar_source,
    get_yfinance_source,
)
from src.scoring.decision_engine import compute_decision


def _summary(ticker: str, decision: object, raw: dict[str, object], elapsed: float) -> str:  # type: ignore[no-untyped-def]
    d = decision
    layer = {layer.layer: round(layer.score, 3) for layer in d.layers}  # type: ignore[attr-defined]
    sm = next(
        (
            p
            for layer in d.layers  # type: ignore[attr-defined]
            for p in layer.pillars
            if p.pillar == "smart_money"
        ),
        None,
    )
    sec_sig = None
    if sm is not None:
        sec_sig = next((s for s in sm.signals if s.name == "13d_13g_filings"), None)
    lines = [
        f"=== {ticker} ({elapsed:.1f}s) ===",
        f"  action          : {d.action.value}   size={d.position_size_pct}%   score={d.total_score:+.3f}",  # type: ignore[attr-defined]
        f"  confidence      : {d.confidence}",  # type: ignore[attr-defined]
        f"  layers          : {layer}",
        f"  current_price   : {raw.get('current_price')}",
        f"  macro_regime    : {raw.get('macro_regime')}",
        f"  vix             : {raw.get('macro_vix')}",
        f"  risk_overrides  : {[o.rule for o in d.risk_overrides]}",  # type: ignore[attr-defined]
        f"  eliminated      : {d.metadata.get('eliminated_by_filters', False)}",  # type: ignore[attr-defined]
        f"  etf_bypass      : {d.metadata.get('etf_bypass', False)}",  # type: ignore[attr-defined]
        f"  raw_signal_keys : {len(raw)}",
    ]
    if sec_sig is not None:
        lines.append(f"  13d_13g signal  : score={sec_sig.score} meta={sec_sig.metadata}")
    return "\n".join(lines)


async def run(tickers: list[str]) -> None:
    fred = get_fred_source()
    yfin = get_yfinance_source()
    openinsider = get_openinsider_source()
    google_trends = get_google_trends_source()
    sec_edgar = get_sec_edgar_source()

    for ticker in tickers:
        start = time.perf_counter()
        try:
            decision, raw, _delta = await compute_decision(
                ticker,
                fred=fred,
                yfin=yfin,
                openinsider=openinsider,
                google_trends=google_trends,
                sec_edgar=sec_edgar,
                db=None,
                persist=False,
            )
            print(_summary(ticker, decision, raw, time.perf_counter() - start))
        except Exception as exc:  # noqa: BLE001 — smoke wants to see every failure
            print(f"=== {ticker} FAILED ({time.perf_counter() - start:.1f}s) ===")
            print(f"  {type(exc).__name__}: {exc!s}"[:500])
        print()


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1:] or ["MSFT"]))
