from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError
from src.backtest.models import (
    BacktestCadence,
    BacktestRunSpec,
    BacktestRunStatus,
    BacktestSnapshotPayload,
    DataQualityStatus,
)


def test_run_spec_requires_from_lte_to() -> None:
    with pytest.raises(ValidationError):
        BacktestRunSpec(
            date_from=date(2024, 1, 1),
            date_to=date(2023, 1, 1),
            cadence=BacktestCadence.WEEKLY,
            universe=["MSFT"],
        )


def test_snapshot_payload_data_quality_enum() -> None:
    payload = BacktestSnapshotPayload(
        run_id=uuid4(),
        ticker="MSFT",
        as_of_date=date(2024, 1, 8),
        decision_input={"placeholder": True},
        data_quality={"macro.yield_curve": DataQualityStatus.OK},
        built_at=datetime.now(UTC),
    )
    assert payload.ticker == "MSFT"
    assert payload.data_quality["macro.yield_curve"] is DataQualityStatus.OK


def test_run_status_completed() -> None:
    assert BacktestRunStatus.COMPLETED.value == "completed"
