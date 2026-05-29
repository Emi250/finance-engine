"""Decision Engine — Layer 1 + 2 + 3 → final Decision (SPEC §8).

This is the convergence point of the deterministic scoring stack. It runs
the three layers in parallel, blends them with the SPEC §8 weights
(30/50/20), maps the total score to an `ActionType` + position size,
computes a coverage-based confidence, applies the Risk Management overlay
(SPEC §11), and persists the result to the `decisions` table.

Special cases (early returns):
- Layer 2 score == LAYER2_ELIMINATED_SENTINEL (-3.0) → action=HOLD,
  position_size_pct=0, metadata flag `eliminated_by_filters`. No risk overlay.
- Layer 2 metadata.etf_bypass=True (SPY, XLE) → proceed normally; decision
  is driven by L1 + L3. We log a note so callers know L2 is muted.

Confidence (MVP, coverage-based):
- For each layer, fraction of non-stub pillars (metadata.status != "stub").
- Weighted by layer weight (macro 0.30, selection 0.50, timing 0.20).
- ETF-bypassed Layer 2 contributes coverage=0 (no per-name fundamentals)
  but its 0.50 weight stays — the decision is then by definition <50%
  confident, which is honest given two layers carry it.

Raw signals dict:
- Extracted from layer/pillar/signal metadata. Used downstream by the
  synthesis prompt (`format_decision_context`) but emitted independently
  so callers that don't need synthesis don't pay the LLM cost.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from src.backtest.weights_config import WeightsConfig
from src.db.models import ActionType as DBActionType
from src.db.models import Decision as DBDecision
from src.db.models import DecisionSource
from src.decisions.delta import compute_decision_delta
from src.decisions.schemas import DecisionDelta
from src.decisions.version import get_app_version
from src.models.portfolio import Portfolio
from src.portfolio.store import load_portfolio
from src.scoring.base import BUY_FAMILY, ActionType, Decision, LayerScore, TimingPlan
from src.scoring.layer1_pipeline import run_layer1
from src.scoring.layer2_selection import (
    LAYER2_ELIMINATED_SENTINEL,
    compute_layer2,
)
from src.scoring.layer3_timing import compute_layer3
from src.scoring.risk import apply_risk_overlay
from src.sources.fred import FredSource
from src.sources.google_trends import GoogleTrendsSource
from src.sources.openinsider import OpenInsiderSource
from src.sources.sec_edgar import SecEdgarSource
from src.sources.yfinance_src import YFinanceSource


@dataclass(frozen=True)
class SnapshotExtras:
    """Decision-time facts that aren't on the Pydantic `Decision` model but
    are required to materialize a full SPEC §14 snapshot row.

    `pre_overlay_action` is captured BEFORE `_apply_overlay` mutates the
    decision; the others are derived from the deterministic layer outputs
    and the portfolio loaded inside the overlay step.
    """

    pre_overlay_action: ActionType
    pillar_scores: dict[str, float]
    layer1_score: float
    layer2_score: float
    layer3_score: float
    pillars_active: int
    entry_price: float | None
    raw_signals: dict[str, Any]
    portfolio_snapshot: dict[str, Any]
    app_version: str | None


logger = structlog.get_logger(__name__)


# Injected AI hook (SPEC §9 Mode 2). The engine stays deterministic and
# LLM-free; callers pass a concrete advisor (e.g. a `functools.partial` over
# `src.ai.decision_advisor.generate_timing_plan`) only when AI enrichment is
# wanted. Returns `(plan, overrides)`; the engine attaches both before persist.
TimingAdvisorFn = Callable[
    [Decision, dict[str, Any], Portfolio, dict[str, float], "str | None"],
    Awaitable[tuple[TimingPlan | None, list[str]]],
]


# ===== SPEC §8 weights =====

LAYER_WEIGHTS: dict[str, float] = {
    "macro": 0.30,
    "selection": 0.50,
    "timing": 0.20,
}


# ===== Action mapping (SPEC §8) =====


def map_score_to_action(total_score: float) -> tuple[ActionType, float]:
    """SPEC §8: total_score → (action, position_size_pct)."""
    if total_score > 1.5:
        return ActionType.STRONG_BUY, 10.0
    if total_score > 0.8:
        return ActionType.BUY, 7.5
    if total_score > 0.3:
        return ActionType.ACCUMULATE, 5.0
    if total_score > -0.3:
        return ActionType.HOLD, 0.0
    if total_score > -0.8:
        return ActionType.TRIM, -50.0
    if total_score > -1.5:
        return ActionType.SELL, -75.0
    return ActionType.STRONG_SELL, -100.0


# ===== Confidence (coverage-based MVP) =====


def compute_confidence(
    layers: list[LayerScore],
    weights_override: WeightsConfig | None = None,
) -> float:
    """Coverage of non-stub pillars, weighted by SPEC §8 layer weights.

    ETF-bypassed Layer 2 (no pillars) is treated as coverage=0; the layer's
    weight still counts against the total, so ETF decisions are honestly
    capped well below 1.0.
    """
    weights = (
        weights_override.layer_weights
        if weights_override is not None and weights_override.layer_weights is not None
        else LAYER_WEIGHTS
    )
    total = 0.0
    for layer in layers:
        weight = weights.get(layer.layer, 0.0)
        if not layer.pillars:
            # ETF bypass or elimination — no pillars to count.
            continue
        non_stub = [p for p in layer.pillars if p.metadata.get("status") != "stub"]
        coverage = len(non_stub) / len(layer.pillars)
        total += coverage * weight
    return round(total, 2)


# ===== Raw signals extraction =====


def _extract_raw_signals(layers: list[LayerScore]) -> dict[str, Any]:
    """Pull the raw, unscaled values from layer/pillar/signal metadata.

    Best-effort: keys are present only when the underlying signal had usable
    data. Missing keys are simply omitted (downstream consumers must tolerate).
    """
    out: dict[str, Any] = {}

    for layer in layers:
        if layer.layer == "macro":
            out["macro_regime"] = layer.regime
            out["macro_score"] = round(layer.score, 3)
            for pillar in layer.pillars:
                for sig in pillar.signals:
                    out[f"macro_{sig.name}"] = sig.value
        elif layer.layer == "selection":
            out["selection_score"] = round(layer.score, 3)
            if layer.metadata.get("etf_bypass"):
                out["selection_etf_bypass"] = True
            if layer.metadata.get("eliminated"):
                out["selection_eliminated_reasons"] = layer.metadata.get("reasons", [])
            for pillar in layer.pillars:
                if pillar.pillar == "smart_money":
                    for sig in pillar.signals:
                        if sig.name == "insider_cluster_buying":
                            out["insider_distinct_buyers_90d"] = sig.metadata.get("distinct_buyers")
                            out["insider_distinct_sellers_90d"] = sig.metadata.get(
                                "distinct_sellers"
                            )
                elif pillar.pillar == "earnings_momentum":
                    for sig in pillar.signals:
                        if sig.name == "eps_revisions_pct_90d":
                            out["eps_revisions_pct_90d"] = sig.metadata.get("pct_change")
                        elif sig.name == "earnings_surprise_last_q":
                            out["last_q_earnings_surprise_pct"] = sig.metadata.get("surprise_pct")
                        elif sig.name == "sales_growth_yoy":
                            out["sales_growth_yoy_pct"] = sig.metadata.get("yoy_pct")
                elif pillar.pillar == "sentiment_contrarian":
                    for sig in pillar.signals:
                        if sig.name == "google_trends_extreme":
                            out["google_trends_52w_percentile"] = sig.metadata.get("percentile_52w")
                        elif sig.name == "short_interest_dynamics":
                            out["short_pct_of_float"] = sig.metadata.get(
                                "short_percent_of_float_pct"
                            )
                            out["short_days_to_cover"] = sig.metadata.get("days_to_cover")
                        elif sig.name == "put_call_ratio":
                            out["put_call_volume_ratio"] = sig.metadata.get("put_call_volume_ratio")
                elif pillar.pillar == "valuation":
                    for sig in pillar.signals:
                        if sig.name == "pe_vs_own_historical":
                            out["forward_over_trailing_pe"] = sig.metadata.get(
                                "forward_over_trailing_pe"
                            )
                            out["trailing_pe"] = sig.metadata.get("trailing_pe")
                            out["forward_pe"] = sig.metadata.get("forward_pe")
                        elif sig.name == "fcf_yield_vs_10y":
                            out["fcf_yield_pct"] = sig.metadata.get("fcf_yield_pct")
                            out["ten_year_yield_pct"] = sig.metadata.get("ten_year_yield_pct")
                            out["fcf_minus_10y_pp"] = sig.metadata.get("spread_pp")
                        elif sig.name == "peg_ratio":
                            out["peg_ratio"] = sig.metadata.get("peg_ratio")
        elif layer.layer == "timing":
            out["timing_score"] = round(layer.score, 3)
            for pillar in layer.pillars:
                for sig in pillar.signals:
                    if sig.name == "support_resistance_distance":
                        out["current_price"] = sig.metadata.get("price")
                        out["sma_50_daily"] = sig.metadata.get("sma50")
                        out["sma_200_daily"] = sig.metadata.get("sma200")
                    elif sig.name == "rsi_weekly":
                        out["rsi_weekly"] = sig.metadata.get("rsi")
                    elif sig.name == "realized_vol_regime":
                        out["realized_vol_30d_annualized"] = sig.metadata.get("annualized_vol_30d")
                        out["realized_vol_percentile_rank"] = sig.metadata.get("percentile_rank")

    return {k: v for k, v in out.items() if v is not None}


# ===== Aggregation =====


def _aggregate_total(
    layers: list[LayerScore],
    weights_override: WeightsConfig | None = None,
) -> float:
    """Weighted blended score (SPEC §8). Clamps to Pydantic [-2, 2] bound."""
    weights = (
        weights_override.layer_weights
        if weights_override is not None and weights_override.layer_weights is not None
        else LAYER_WEIGHTS
    )
    total = sum(layer.score * weights[layer.layer] for layer in layers)
    return max(-2.0, min(2.0, total))


def _eliminated_decision(
    ticker: str, layers: list[LayerScore], ts: datetime, raw_signals: dict[str, Any]
) -> Decision:
    """Build a SELL decision for filter-eliminated tickers (Layer 2 == -3).

    Rationale: filters are deterministic quality checks. If a ticker fails them,
    we don't want to enter (no-op if we don't hold it) AND we want out (clear
    exit signal if we do). `SELL` handles both. `confidence=1.0` because the
    elimination is rule-based — no probabilistic guess involved.
    """
    selection = next((layer for layer in layers if layer.layer == "selection"), None)
    reasons = (selection.metadata.get("reasons") if selection else []) or []
    raw_signals["selection_eliminated_reasons"] = reasons
    return Decision(
        ticker=ticker,
        timestamp=ts,
        total_score=-2.0,
        action=ActionType.SELL,
        position_size_pct=-100.0,
        layers=layers,
        reasoning_md="",
        timing_plan=None,
        confidence=1.0,
        risk_overrides=[],
        claude_overrides=[],
        metadata={
            "eliminated_by_filters": True,
            "elimination_reasons": reasons,
        },
    )


async def _run_layers(
    ticker: str,
    *,
    fred: FredSource,
    yfin: YFinanceSource,
    openinsider: OpenInsiderSource,
    google_trends: GoogleTrendsSource | None = None,
    sec_edgar: SecEdgarSource | None = None,
    weights_override: WeightsConfig | None = None,
) -> tuple[LayerScore, LayerScore, LayerScore]:
    """Run all 3 layers concurrently.

    Layer 1 (macro) is ticker-independent but kept in the gather() for the
    code clarity (and so its cache benefit is realized — FRED has 4h TTL).

    `fred` is now also passed to Layer 2 (for the DGS10 10y treasury yield
    used by the valuation pillar's FCF-yield-spread signal); `google_trends`
    feeds the sentiment_contrarian pillar; `sec_edgar` feeds the smart_money
    pillar's 13D/13G signal.

    `weights_override`, when not None, forwards to each layer aggregator so
    backtests can replay the same decisions with alternate weights.
    """
    l1_task = run_layer1(fred, yfin, weights_override=weights_override)
    l2_task = compute_layer2(
        ticker,
        yfin=yfin,
        openinsider=openinsider,
        fred=fred,
        google_trends=google_trends,
        sec_edgar=sec_edgar,
        weights_override=weights_override,
    )
    l3_task = compute_layer3(ticker, yfin=yfin, weights_override=weights_override)
    l1, l2, l3 = await asyncio.gather(l1_task, l2_task, l3_task)
    return l1, l2, l3


# ===== Persistence =====


async def persist_decision(
    decision: Decision,
    db: AsyncSession,
    extras: SnapshotExtras | None = None,
    source: DecisionSource = DecisionSource.ON_DEMAND,
) -> int:
    """Insert one immutable decision snapshot row and return its id.

    Each call inserts a new row — the (ticker, date) uniqueness was dropped
    to allow multiple snapshots per day, which is what delta detection
    needs. `extras` carries SPEC §14 fields that aren't on the Pydantic
    `Decision` model (pre_overlay_action, pillar_scores, entry_price,
    raw_signals, portfolio_snapshot, app_version).

    `extras=None` is supported for backward compatibility with tests that
    stub this function — the row goes in with NULLs in the new columns.
    """
    layers_payload: dict[str, Any] = {
        "layers": [layer.model_dump(mode="json") for layer in decision.layers],
        "metadata": decision.metadata,
    }
    timing_plan_json = (
        decision.timing_plan.model_dump(mode="json") if decision.timing_plan is not None else None
    )
    risk_overrides_json: list[dict[str, Any]] = [
        ov.model_dump(mode="json") for ov in decision.risk_overrides
    ]

    row = DBDecision(
        ticker=decision.ticker,
        date=decision.timestamp.date(),
        total_score=decision.total_score,
        action=DBActionType(decision.action.value),
        position_size=decision.position_size_pct,
        reasoning_md=decision.reasoning_md or None,
        layers_json=layers_payload,
        timing_plan_json=timing_plan_json,
        confidence=decision.confidence,
        risk_overrides=risk_overrides_json,
        claude_overrides=decision.claude_overrides,
        source=source,
    )
    if extras is not None:
        row.pre_overlay_action = DBActionType(extras.pre_overlay_action.value)
        row.pillar_scores = extras.pillar_scores
        row.layer1_score = extras.layer1_score
        row.layer2_score = extras.layer2_score
        row.layer3_score = extras.layer3_score
        row.pillars_active = extras.pillars_active
        row.entry_price = extras.entry_price
        row.raw_signals = extras.raw_signals
        row.portfolio_snapshot = extras.portfolio_snapshot
        row.app_version = extras.app_version

    db.add(row)
    await db.flush()
    assert row.id is not None
    await db.commit()
    return row.id


# ===== Snapshot helpers =====


def _flatten_pillar_scores(layers: list[LayerScore]) -> dict[str, float]:
    """Flatten layer.pillars[*].score into a single ticker-level map.

    Two pillars with the same name across different layers (which doesn't
    happen today — names are globally unique — but could in theory) would
    collide; we'd silently keep the last one. The current layer roster
    makes this safe.
    """
    out: dict[str, float] = {}
    for layer in layers:
        for pillar in layer.pillars:
            out[pillar.pillar] = float(pillar.score)
    return out


def _per_layer_scores(layers: list[LayerScore]) -> tuple[float, float, float]:
    """Return (macro, selection, timing) scores. Missing layers default to 0.0."""
    by_name = {layer.layer: float(layer.score) for layer in layers}
    return (
        by_name.get("macro", 0.0),
        by_name.get("selection", 0.0),
        by_name.get("timing", 0.0),
    )


def _count_active_pillars(layers: list[LayerScore]) -> int:
    """Pillars whose metadata.status is not 'stub'."""
    return sum(
        1 for layer in layers for pillar in layer.pillars if pillar.metadata.get("status") != "stub"
    )


# ===== Entry point =====


async def compute_decision(
    ticker: str,
    *,
    fred: FredSource,
    yfin: YFinanceSource,
    openinsider: OpenInsiderSource,
    google_trends: GoogleTrendsSource | None = None,
    sec_edgar: SecEdgarSource | None = None,
    db: AsyncSession | None = None,
    persist: bool = True,
    as_of: datetime | None = None,
    source: DecisionSource = DecisionSource.ON_DEMAND,
    timing_advisor: TimingAdvisorFn | None = None,
    weights_override: WeightsConfig | None = None,
) -> tuple[Decision, dict[str, Any], DecisionDelta]:
    """End-to-end decision for one ticker.

    Returns `(decision, raw_signals, delta)`.
    - `raw_signals` is the unscaled inputs dict the synthesis prompt expects.
    - `delta` is the change vs. the latest previous snapshot for the same
      ticker. When `db is None` or the ticker has no history, `delta`
      still returns a valid `DecisionDelta` with `has_previous=False`.

    Ordering note: the delta is computed BEFORE persistence, so the new
    snapshot is never compared against itself.

    `db` is required when `persist=True`. Pass `persist=False` + `db=None`
    for in-memory dry runs.

    `timing_advisor` (SPEC §9 Mode 2) is an optional injected hook: when
    provided AND the action is in `BUY_FAMILY`, it produces a `TimingPlan`
    that is attached BEFORE persistence (so the snapshot's `timing_plan_json`
    is populated). Keeping it injected preserves the engine's determinism —
    the LLM dependency lives in `src.ai.decision_advisor`, not here. Failures
    degrade to `timing_plan=None` and never block the decision.
    """
    normalized = ticker.upper()
    ts = as_of or datetime.now(UTC)
    log = logger.bind(component="decision_engine", ticker=normalized)
    log.info("decision_compute_start")

    layer1, layer2, layer3 = await _run_layers(
        normalized,
        fred=fred,
        yfin=yfin,
        openinsider=openinsider,
        google_trends=google_trends,
        sec_edgar=sec_edgar,
        weights_override=weights_override,
    )
    layers = [layer1, layer2, layer3]
    raw_signals = _extract_raw_signals(layers)

    # ---- Filter elimination: short-circuit (preliminary SELL, overlay decides) ----
    if layer2.score == LAYER2_ELIMINATED_SENTINEL:
        decision = _eliminated_decision(normalized, layers, ts, raw_signals)
        log.info(
            "decision_eliminated_by_filters",
            reasons=layer2.metadata.get("reasons"),
        )
        pre_overlay_action = decision.action
        decision, portfolio, _prices, _sector = await _apply_overlay(
            decision, normalized, raw_signals, yfin=yfin
        )
        delta = await _resolve_delta(db, normalized, decision, layers, ts, persist=persist)
        if persist and db is not None:
            extras = _build_extras(
                pre_overlay_action=pre_overlay_action,
                layers=layers,
                raw_signals=raw_signals,
                portfolio=portfolio,
            )
            await persist_decision(decision, db, extras=extras, source=source)
        return decision, raw_signals, delta

    # ---- ETF: proceed normally, decision is driven by L1 + L3 ----
    is_etf = bool(layer2.metadata.get("etf_bypass"))
    if is_etf:
        log.info(
            "decision_etf_processing",
            reason="Layer 2 bypassed — decision driven by Layer 1 (macro) + Layer 3 (technical)",
        )

    # ---- Aggregate ----
    total_score = _aggregate_total(layers, weights_override)
    action, position_size_pct = map_score_to_action(total_score)
    confidence = compute_confidence(layers, weights_override)

    decision_metadata: dict[str, Any] = {}
    if is_etf:
        decision_metadata["etf_bypass"] = True

    decision = Decision(
        ticker=normalized,
        timestamp=ts,
        total_score=total_score,
        action=action,
        position_size_pct=position_size_pct,
        layers=layers,
        reasoning_md="",
        timing_plan=None,
        confidence=confidence,
        risk_overrides=[],
        claude_overrides=[],
        metadata=decision_metadata,
    )

    # Captured before the overlay can mutate `decision.action` — required for
    # the audit chain (SPEC §14) so we know what the deterministic stack
    # produced independently of the risk rules.
    pre_overlay_action = decision.action

    # ---- Risk overlay (SPEC §11) ----
    decision, portfolio, prices, sector = await _apply_overlay(
        decision, normalized, raw_signals, yfin=yfin
    )

    # ---- Tactical timing plan (SPEC §9 Mode 2, optional injected AI) ----
    await _maybe_attach_timing_plan(
        decision,
        raw_signals,
        portfolio=portfolio,
        prices=prices,
        sector=sector,
        timing_advisor=timing_advisor,
        log=log,
    )

    log.info(
        "decision_computed",
        total_score=decision.total_score,
        action=decision.action.value,
        position_size_pct=decision.position_size_pct,
        confidence=decision.confidence,
        risk_overrides=len(decision.risk_overrides),
        timing_plan=decision.timing_plan is not None,
        etf_bypass=is_etf,
    )

    delta = await _resolve_delta(db, normalized, decision, layers, ts, persist=persist)

    if persist and db is not None:
        extras = _build_extras(
            pre_overlay_action=pre_overlay_action,
            layers=layers,
            raw_signals=raw_signals,
            portfolio=portfolio,
        )
        await persist_decision(decision, db, extras=extras, source=source)

    return decision, raw_signals, delta


async def _resolve_delta(
    db: AsyncSession | None,
    ticker: str,
    decision: Decision,
    layers: list[LayerScore],
    ts: datetime,
    *,
    persist: bool,
) -> DecisionDelta:
    """Compute the delta vs. the latest persisted SCHEDULED snapshot.

    The `persist` flag is unused here on purpose: delta is read-only, so
    we want it to work whenever a DB session is available, regardless of
    whether the new row will be written. When `db is None` we fall back
    to a no-previous delta.

    Importantly invoked BEFORE `persist_decision` so the new row is never
    compared against itself.
    """
    del persist  # signature kept for callers, but delta is read-only.
    pillar_scores = _flatten_pillar_scores(layers)
    if db is None:
        from src.decisions.delta import _build_no_previous_delta

        return _build_no_previous_delta(ticker, decision.total_score, decision.action)
    return await compute_decision_delta(
        db,
        ticker,
        new_total_score=decision.total_score,
        new_action=decision.action,
        new_pillar_scores=pillar_scores,
        now=ts,
    )


def _build_extras(
    *,
    pre_overlay_action: ActionType,
    layers: list[LayerScore],
    raw_signals: dict[str, Any],
    portfolio: Portfolio,
) -> SnapshotExtras:
    """Build the per-snapshot extras payload from the decision-time facts."""
    layer1_score, layer2_score, layer3_score = _per_layer_scores(layers)
    entry_price_raw = raw_signals.get("current_price")
    entry_price = (
        float(entry_price_raw)
        if isinstance(entry_price_raw, (int, float)) and entry_price_raw > 0
        else None
    )
    return SnapshotExtras(
        pre_overlay_action=pre_overlay_action,
        pillar_scores=_flatten_pillar_scores(layers),
        layer1_score=layer1_score,
        layer2_score=layer2_score,
        layer3_score=layer3_score,
        pillars_active=_count_active_pillars(layers),
        entry_price=entry_price,
        raw_signals=raw_signals,
        portfolio_snapshot=portfolio.model_dump(mode="json"),
        app_version=get_app_version(),
    )


async def _apply_overlay(
    decision: Decision,
    ticker: str,
    raw_signals: dict[str, Any],
    *,
    yfin: YFinanceSource,
) -> tuple[Decision, Portfolio, dict[str, float], str | None]:
    """Load portfolio, gather prices + sector, run the risk overlay.

    Returns the (mutated) decision, the portfolio that was loaded, the resolved
    `prices` map, and the ticker's `sector`. The portfolio is captured into the
    snapshot so historical decisions can be re-explained against the holdings at
    decision time; `prices`/`sector` are reused by the optional timing advisor.

    Failures degrade gracefully: portfolio loads to defaults if the JSON
    is missing; sector lookup returns None and the overlay skips
    `max_sector_pct` (with a warning); price-fetch errors fall back to
    cost_basis inside the Portfolio model.
    """
    portfolio: Portfolio = await load_portfolio()
    current_price = float(raw_signals.get("current_price") or 0.0)
    sector = await yfin.fetch_sector(ticker)
    prices: dict[str, float] = {}
    if current_price > 0:
        prices[ticker] = current_price

    other_tickers = [t for t in portfolio.positions if t != ticker]
    if other_tickers:
        fetched = await asyncio.gather(
            *(yfin.fetch_current_price(t) for t in other_tickers),
            return_exceptions=True,
        )
        for other, value in zip(other_tickers, fetched, strict=True):
            if isinstance(value, BaseException):
                continue
            if isinstance(value, (int, float)) and value > 0:
                prices[other] = float(value)

    decision, overrides = await apply_risk_overlay(
        decision,
        portfolio=portfolio,
        current_price=current_price,
        ticker=ticker,
        sector=sector,
        prices=prices,
    )
    decision.risk_overrides = overrides
    return decision, portfolio, prices, sector


async def _maybe_attach_timing_plan(
    decision: Decision,
    raw_signals: dict[str, Any],
    *,
    portfolio: Portfolio,
    prices: dict[str, float],
    sector: str | None,
    timing_advisor: TimingAdvisorFn | None,
    log: Any,
) -> None:
    """Attach a Gemini timing plan to `decision` in-place (SPEC §9 Mode 2).

    No-op unless an advisor is injected AND the action is in `BUY_FAMILY`. The
    advisor call is wrapped so any Gemini/validation failure degrades to
    `timing_plan=None` — it must never block the deterministic decision.
    """
    if timing_advisor is None or decision.action not in BUY_FAMILY:
        return
    try:
        plan, overrides = await timing_advisor(decision, raw_signals, portfolio, prices, sector)
    except Exception as exc:  # noqa: BLE001 — best-effort, never blocks the decision
        log.warning(
            "timing_advisor_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        return
    if plan is not None:
        decision.timing_plan = plan
        if overrides:
            decision.claude_overrides = [*decision.claude_overrides, *overrides]


__all__ = [
    "LAYER_WEIGHTS",
    "SnapshotExtras",
    "TimingAdvisorFn",
    "compute_confidence",
    "compute_decision",
    "map_score_to_action",
    "persist_decision",
]
