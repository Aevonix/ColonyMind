"""Prefer a qualified idle alternative when background work would compete with chat."""
from __future__ import annotations

import os


def preference(family, priority, capacity):
    """Only configured peers can change order. Never add, deny or reserve a route.

    The existing load includes assigned workers and unconfirmed leases. Keep
    owner jobs and light loads on the original plan. Require both an explicit
    family pair and substantial spare capacity at the alternative.
    """
    if priority not in {"own", "auto", "upkeep"} or not capacity.fresh:
        return 0
    policy = os.getenv("COLONYMIND_BACKGROUND_OVERFLOW", "").strip()
    primary, sep, alternate = policy.partition(">")
    if not sep or not primary or not alternate or alternate == primary or ">" in alternate:
        return 0
    if family == primary and capacity.pressure >= 0.60:
        return 1
    if family == alternate and capacity.pressure < 0.40:
        return -1
    return 0


def select(choices):
    """Only replace an overloaded first choice. Keep other route chains intact."""
    best = min(choices)
    if best[-1] == 1:
        spare = [key for key in choices if key[-1] == -1]
        if spare:
            return min(spare)
    return best
