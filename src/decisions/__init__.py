"""Decision snapshot + delta — DB-backed history and change detection.

The deterministic scoring stack lives in `src/scoring/`. This module sits
one layer above it: it owns the persisted decision snapshot shape (read
models for /decision/latest and /decision/history) and the delta logic
that compares a new decision against the latest previously-persisted one.

Delta detection is the foundation for SPEC §13 alerts — the three boolean
flags on `DecisionDelta` (`is_significant_score_change`, `is_new_strong_signal`,
`action_threshold_crossed`) are the alert-worthy events the next sprint
will trigger Telegram pings on.
"""

from src.decisions.delta import compute_decision_delta
from src.decisions.schemas import DecisionDelta, DecisionSnapshotOut, PillarDelta

__all__ = [
    "DecisionDelta",
    "DecisionSnapshotOut",
    "PillarDelta",
    "compute_decision_delta",
]
