"""Pure UTC deadline and warning boundaries shared by scheduling and the duty drive."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from colonymind.util.temporal import parse_utc_timestamp


def _instant(value: Any) -> Optional[datetime]:
    if isinstance(value, bool):
        return None
    try:
        parsed = parse_utc_timestamp(value)
        return parsed.astimezone(timezone.utc) if parsed is not None else None
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def heads_up_at(row: Dict[str, Any], due: Optional[datetime] = None) -> Optional[datetime]:
    """When the person asked to be warned about a commitment, or None.

    The extractor records it as ``metadata.heads_up_at`` (ISO) or
    ``metadata.lead_minutes`` (before the deadline); a row with no deadline
    has no heads-up.
    """
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    due = _instant(due if due is not None else row.get("due_at"))
    if due is None:
        return None
    at = _instant(metadata.get("heads_up_at"))
    if at is None and not isinstance(metadata.get("lead_minutes"), bool):
        try:
            lead = float(metadata.get("lead_minutes"))
            at = due - timedelta(minutes=lead) if lead > 0 else None
        except (TypeError, ValueError, OverflowError):
            return None
    return at if at is not None and at < due else None


def schedule_signature(row: dict) -> Optional[tuple]:
    """Only externally meaningful time changes re-arm the timer, never a pending-to-overdue flip."""
    if row.get("status") not in ("pending", "overdue") or not row.get("due_at"):
        return None
    return row["due_at"], heads_up_at(row)


def deadline_event(row: dict, now: datetime, view: str) -> Optional[datetime]:
    """Choose a single event for a schedule. A missed warning expires at the deadline."""
    due = _instant(row.get("due_at"))
    if due is None:
        return None
    if due <= now:
        return due if view in ("ready", "due") else None
    if view == "due":
        return None
    if view == "upcoming":
        return due
    warning = heads_up_at(row, due)
    if view == "next":
        return warning if warning is not None and warning > now else due
    return warning if warning is not None and warning <= now else None
