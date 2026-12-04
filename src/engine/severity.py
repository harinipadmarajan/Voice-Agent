"""Severity ranking and overall audit status classification."""

from __future__ import annotations

from typing import Optional

from src.engine.schemas import AuditStatus, Severity, ViolationDetail

_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
}


def highest_severity(violations: list[ViolationDetail]) -> Optional[Severity]:
    """Return the highest severity present across violations, or None if empty."""
    if not violations:
        return None
    return max((v.severity for v in violations), key=lambda s: _SEVERITY_ORDER[s])


def classify_audit_outcome(violations: list[ViolationDetail]) -> tuple[AuditStatus, bool]:
    """Determine overall AuditStatus and review_required flag from violations.

    Rules:
    - Any confirmed (review_required=False) violation -> FLAGGED.
      If additional uncertain violations also exist, review_required=True.
    - Only uncertain / ambiguous violations (all have review_required=True) -> REVIEW_REQUIRED.
    - Zero violations -> PASS, review_required=False.
    """
    if not violations:
        return AuditStatus.PASS, False

    has_confirmed = any(not v.review_required for v in violations)
    needs_review = any(v.review_required for v in violations)

    if has_confirmed:
        return AuditStatus.FLAGGED, needs_review
    return AuditStatus.REVIEW_REQUIRED, True
