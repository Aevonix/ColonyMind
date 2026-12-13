"""Break close semantic matches using recent, independently scored lesson uses.

The initiative store owns the evidence. Reading it on demand makes corrected
verdicts, deletions and restarts visible without a separate cache or model call.
Only already eligible active lessons reach this stage.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Callable, Iterable

from colonymind.util.temporal import parse_utc

if TYPE_CHECKING:
    from colonymind.initiatives.models import StoredInitiative
    from .lessons import Lesson

# Policy choices. Only repeated net wins change an ordering. The adjustment
# is capped at 0.02 cosine similarity and shrunk toward zero for small samples.
MAX_BONUS = 0.02
MIN_NET_WINS = 2
RECENT_ROWS = 64


def rerank(
    ranked: list[tuple[float, Lesson]],
    read: Callable[[], Iterable[StoredInitiative]],
    lesson_ids: Callable[[StoredInitiative], Iterable[str]],
    result: Callable[[StoredInitiative], str | None],
    *,
    slots: int,
) -> list[tuple[float, Lesson]]:
    """Return raw cosine scores, with a bounded change to ordering only."""
    if not any(a[0] - b[0] < MAX_BONUS for a, b in zip(ranked[:slots], ranked[1:slots + 1])):
        return ranked
    floor = ranked[min(slots, len(ranked)) - 1][0] - MAX_BONUS
    admitted = {lesson.id: parse_utc(lesson.admitted_at) for score, lesson in ranked if score > floor}
    wins, losses = Counter(), Counter()
    for row in read():
        # One intention, one vote per lesson. An older admission of an erased
        # and later re-created procedure can have the same content-based id.
        when = parse_utc(row.created_at)
        relevant = {ident for ident in lesson_ids(row)
                    if when is not None and admitted.get(ident) is not None and when >= admitted[ident]}
        if not relevant:
            continue
        verdict = result(row)
        if verdict == "win":
            wins.update(relevant)
        elif verdict == "loss":
            losses.update(relevant)

    def priority(item):
        score, lesson = item
        won, lost = wins[lesson.id], losses[lesson.id]
        if won - lost < MIN_NET_WINS:
            return score
        return score + MAX_BONUS * (won - lost) / (won + lost + 2)

    return sorted(ranked, key=priority, reverse=True)
