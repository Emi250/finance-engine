"""Macro (Layer 1) routes — SPEC §15 sprint 2."""

from __future__ import annotations

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.ai.client import AIClientError
from src.ai.decision_advisor import synthesize_macro_regime
from src.api.dependencies import get_fred_source, get_yfinance_source
from src.scoring.base import LayerScore
from src.scoring.layer1_pipeline import run_layer1
from src.sources.base import SourceError
from src.sources.fred import FredSource
from src.sources.yfinance_src import YFinanceSource

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/macro", tags=["macro"])


class MacroCurrentResponse(LayerScore):
    """Layer 1 macro score plus optional Gemini synthesis.

    `synthesis_md` is populated only when the client passes `?synthesis=true`.
    """

    synthesis_md: str | None = None


@router.get(
    "/current",
    response_model=MacroCurrentResponse,
    summary="Layer 1 macro score from latest available data",
)
async def get_macro_current(
    fred: Annotated[FredSource, Depends(get_fred_source)],
    yfin: Annotated[YFinanceSource, Depends(get_yfinance_source)],
    synthesis: Annotated[
        bool,
        Query(description="If true, attach Gemini-generated reasoning markdown."),
    ] = False,
) -> MacroCurrentResponse:
    """Run Layer 1 (macro) and optionally attach an LLM-generated narrative.

    Pulls T10Y2Y / HY OAS / NFCI from FRED and VIX / DXY from yfinance, applies
    SPEC §5 thresholds, and returns a weighted score plus regime classification.

    When `synthesis=true`, the response also carries a `synthesis_md` field
    with Gemini's reasoning. Token usage is logged via the `ai_call_ok` event
    emitted by the Gemini client.
    """
    try:
        layer = await run_layer1(fred, yfin)
    except SourceError as exc:
        logger.error("macro_current_source_error", error=str(exc)[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"upstream data source failed: {exc}",
        ) from exc
    except ValueError as exc:
        # `compute_layer1` raises when no signals are present.
        logger.error("macro_current_no_signals", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    synthesis_md: str | None = None
    if synthesis:
        try:
            synthesis_md = await synthesize_macro_regime(layer)
        except AIClientError as exc:
            logger.error("macro_current_synthesis_error", error=str(exc)[:200])
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"synthesis layer failed: {exc}",
            ) from exc

    return MacroCurrentResponse(**layer.model_dump(), synthesis_md=synthesis_md)


__all__ = ["MacroCurrentResponse", "router"]
