"""Select actionable owner commitments without replaying the newest page.

This module owns neither task execution nor conversation. The ordinary idea
pipeline checks quotes, current sources, copy, policy and worker capacity.
Only digests, counts and times survive in the review cursor.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta

from colonymind.commitments.parties import party
from colonymind.config import env_choice
from colonymind.util.temporal import parse_utc

from .ideas import FAMILIES, digest, dumps

WINDOW = 256
BATCH_SIZE = 4
LOOKAHEAD = timedelta(hours=48)
MAX_AGE = timedelta(hours=48)
INTERVAL = timedelta(minutes=10)
RETRY_AFTER = timedelta(minutes=30)
MAX_BYTES = 64_000 // BATCH_SIZE
MESSAGE_KINDS = {"check_in", "notice", "cadence", "reminder"}


def enabled():
    return env_choice("COLONYMIND_IDEA_DISCOVERY", ("incremental", "classic"), "classic") == "incremental"


def eligibility(row, owner, now, *, lookahead=LOOKAHEAD, max_age=MAX_AGE):
    """Return a reason or None. The duty drive owns delivery and past deadlines."""
    if (not owner or row.get("person_id") != owner or not row.get("id")
            or row.get("status") != "pending" or not str(row.get("description") or "").strip()):
        return "inactive"
    meta = row.get("metadata") or {}
    if not isinstance(meta, dict):
        return "inactive"
    if (str(meta.get("kind") or "") in MESSAGE_KINDS or meta.get("recipient") or meta.get("content")
            or party(meta.get("obligor"), owner_names=[owner]) not in {None, "owner", "assistant"}):
        return "other_work"
    due = parse_utc(row.get("due_at"))
    if due is not None:
        if due <= now or due > now + lookahead:
            return "outside_window"
    else:
        if row.get("due_at") or "reschedule" in meta:
            return "held"
        made = parse_utc(row.get("made_at"))
        if made is None or not timedelta(minutes=1) <= now - made <= max_age:
            return "outside_window"
    if len(dumps(row).encode()) > MAX_BYTES:
        return "oversize"
    return None


def revision(row):
    """A reminder count, priority update or changing clock cannot rearm work."""
    return digest([row["person_id"], row["id"], row["description"], row.get("due_at")])


def action_keys(owner, row):
    """Match a commitment-only card under any family, including an earlier release."""
    return {digest([owner, family, [("owner", "", row["id"])]]) for family in (*FAMILIES, "discovery")}


@dataclass(frozen=True)
class Batch:
    rows: tuple[dict, ...]
    counts: dict[str, int]
    project: str | None = None

    def revisions(self):
        stamps = [revision(row) for row in self.rows]
        # A joint review never consumes a later individual deadline.
        return [digest([self.project, sorted(stamps)])] if self.project else stamps


def select(rows, *, owner, now, meta, covered, actions):
    """Pure bounded preview. A failed batch waits behind evidence never tried."""
    state = meta.get("discovery") or {}
    seen = set(state.get("seen", ()))
    failed = state.get("failed", {})
    counts = Counter()
    ranked = []
    for row in rows[:WINDOW]:
        reason = eligibility(row, owner, now)
        if reason:
            counts[reason] += 1
            continue
        stamp = revision(row)
        if stamp in seen:
            counts["unchanged"] += 1
            continue
        if row["id"] in covered or (actions and actions.intersection(action_keys(owner, row))):
            counts["covered"] += 1
            continue
        retry = parse_utc(failed.get(stamp))
        if retry and retry > now:
            counts["backoff"] += 1
            continue
        due = parse_utc(row.get("due_at"))
        # Earlier deadlines first, then priority and oldest waiting undated work.
        key = (bool(retry), due is None, due or now, -int(row.get("priority") or 0),
               parse_utc(row.get("made_at")) or now, row["id"])
        ranked.append((key, row))
    chosen = tuple(row for _, row in sorted(ranked, key=lambda item: item[0])[:BATCH_SIZE])
    counts.update(selected=len(chosen), waiting=len(ranked) - len(chosen))
    return Batch(chosen, dict(counts))


def record(meta, batch, now, *, success):
    """Advance only the inspected revisions. Empty valid answers count as inspected."""
    state = meta.setdefault("discovery", {})
    failed = state.setdefault("failed", {})
    seen = list(state.get("seen", ()))
    for stamp in batch.revisions():
        if success or stamp in failed:
            # One delayed retry per revision. A single poison input cannot consume
            # the entire daily inference allowance.
            failed.pop(stamp, None)
            seen.append(stamp)
        else:
            failed[stamp] = (now + RETRY_AFTER).isoformat()
    state["seen"] = seen[-2 * WINDOW:]
    state["failed"] = dict(sorted(failed.items(), key=lambda item: item[1])[-WINDOW:])
    state["next_at"] = (now + INTERVAL).isoformat()


async def discover(ideas, now, meta, *, busy_projects=()):
    """Inspect one bounded window, and leave the existing synthesis queue in control."""
    state = meta.get("discovery") or {}
    next_at = parse_utc(state.get("next_at"))
    if next_at is not None and now < next_at:
        return None
    authority = getattr(ideas.mind, "authority", None)
    if authority is not None and not authority.tokens_allowed():
        return None
    listing = await asyncio.to_thread(ideas.mind.commitments.list, person_id=ideas.owner,
                                      status=["pending", "overdue"], limit=WINDOW)
    rows = listing["commitments"]
    # Collection may have queued a connector refresh while the listing ran.
    meta = ideas.meta()
    if not rows or meta.get("pending_at") or not ideas.mind.enabled:
        return None
    if "discovery" not in meta:
        # Import only a successful, exact commitment-only input fingerprint.
        # A failed, partial or pending classic refresh remains eligible.
        last = meta.get("last_refresh") or {}
        previous = [(f"commitment:{r['id']}", digest(r)) for r in rows[:16]]
        if (last.get("model_calls") and not last.get("failure")
                and last.get("input_watermark") == digest(previous)):
            meta["discovery"] = {"seen": [revision(r) for r in rows[:16]
                                           if eligibility(r, ideas.owner, now) is None]}
            ideas.save_meta(meta)
    from . import project_ideas
    groups = project_ideas.groups(rows, ideas.owner, now)
    ordinary = project_ideas.ordinary_rows(rows, ideas.owner, now)
    for project in busy_projects:
        groups.pop(project, None)
    # The common idle tick performs no extra initiative reads.
    seen = set((meta.get("discovery") or {}).get("seen", ()))
    if not groups and not any(eligibility(row, ideas.owner, now) is None and revision(row) not in seen
                              for row in ordinary):
        return None
    covered = ideas.store.covered_commitments({r["id"] for r in rows})
    actions = ideas.store.issued_idea_actions(ideas.owner)
    batch = select(ordinary, owner=ideas.owner, now=now, meta=meta, covered=covered, actions=actions)
    if groups:
        batch = project_ideas.choose(groups, owner=ideas.owner, now=now, meta=meta, covered=covered,
                                      actions=actions, ordinary=batch)
    return batch if batch.rows else None
