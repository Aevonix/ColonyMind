"""Bound the work of a tick after eligibility, urgency and feedback are known."""
from __future__ import annotations

from .affect import postponable
from .concerns import CAPACITY
from .drives import former_keys
from .rank import OUTREACH_TYPES


def unformed(pairs, store, concerns, now):
    """Fetch dedup keys in one read. The final write still checks each key."""
    keyed = [(concern, candidate, (concern.dedup_key, *former_keys(candidate)))
             for concern, candidate in pairs]
    existing = store.existing_keys({key for _, _, keys in keyed for key in keys})
    available = []
    for concern, candidate, keys in keyed:
        if not existing.isdisjoint(keys):
            concerns.drop(concern.id, note="already intended", now=now)
        elif len(available) < CAPACITY:
            available.append((concern, candidate))
    return available


def ready(ranked, *, limit, owed, deliberation):
    """Reserve scarce slots in rank order before lesson retrieval or model work."""
    selected, waiting = [], []
    calls = None
    outreach = False
    for candidate, score in ranked:
        if len(selected) >= limit:
            break
        if owed and postponable(candidate):
            waiting.append(candidate.title)
            continue
        if outreach and candidate.type in OUTREACH_TYPES:
            continue
        if candidate.open_ended and deliberation.available:
            if calls is None:
                calls = (deliberation.max_calls_per_tick - deliberation.calls_this_tick
                         if deliberation.may_call() else 0)
            if calls <= 0:
                continue
            calls -= 1
        selected.append((candidate, score))
        outreach |= candidate.type in OUTREACH_TYPES
    return selected, waiting
