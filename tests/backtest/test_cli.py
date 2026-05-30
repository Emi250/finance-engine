"""CLI smoke tests for ``scripts.backtest``.

Verifies the click wiring without booting the DB or sources: the ``run``
sub-command's three internal drivers are patched, and we assert they
were each awaited exactly once.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

from click.testing import CliRunner
from scripts.backtest import cli


def test_cli_ingest_help() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "--from" in result.output
    assert "--cadence" in result.output


def test_cli_run_dispatches_three_phases() -> None:
    """The ``run`` subcommand should call ingest, replay, and evaluate."""
    with (
        patch(
            "scripts.backtest._do_ingest",
            new_callable=AsyncMock,
            return_value=uuid4(),
        ) as mock_ingest,
        patch("scripts.backtest._do_replay", new_callable=AsyncMock) as mock_replay,
        patch("scripts.backtest._do_evaluate", new_callable=AsyncMock) as mock_eval,
    ):
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "run",
                "--from",
                "2024-01-01",
                "--to",
                "2024-03-31",
                "--universe",
                "tier1",
                "--cadence",
                "weekly",
            ],
        )

        assert result.exit_code == 0, result.output
        mock_ingest.assert_awaited_once()
        mock_replay.assert_awaited_once()
        mock_eval.assert_awaited_once()
