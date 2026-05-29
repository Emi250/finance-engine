"""Outcome tracking — file-based per-decision return / alpha measurement.

Persists one `DecisionOutcome` per (ticker, decision_timestamp) pair under
`.data/outcomes/{TICKER}.jsonl`. Each outcome carries three measurement
windows (D30 / D60 / D90); a daily job (`OutcomeEvaluator.run_evaluation_cycle`)
fills them in as each window's target date matures.

The store is intentionally file-based — the SPEC §4 `predictions_outcomes` DB
table is reserved for a later phase; until then we want the audit trail next
to the JSONL fixtures the rest of the personal workflow already produces.
"""
