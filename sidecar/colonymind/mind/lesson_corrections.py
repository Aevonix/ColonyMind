"""Check for a quoted value substitution inside an otherwise repetitive lesson."""

from __future__ import annotations

import re


def replaced_value(before: str, after: str, value: str, *, reply: str, quote: str, message: str) -> bool:
    """An explicit value in the correction replaces what the preceding reply actually used.

    Match a single edit in the advice itself. Shared title and scope can dominate a similarity
    score. A restatement, an appended detail or a value appearing on both sides is insufficient.
    """
    from colonymind.memory.learning import literals, normal

    def contains(text: str, phrase: str) -> bool:
        return f" {phrase} " in f" {normal(text)} "

    def stated(text: str, phrase: str) -> bool:
        # Use the full sentence, since a quote may start after a negation or a colon.
        # An initial "No," rejects the preceding answer. A question does not assert a value.
        parts = [s for s in re.split(r"(?<=[.!?。！？])", text) if contains(s, phrase)]
        return bool(parts) and all(not s.endswith(("?", "？"))
                                   and not literals(re.sub(r"^\s*no\s*[,，]", "", s, flags=re.IGNORECASE)).negations
                                   for s in parts)

    value = normal(value)
    if not value or not contains(quote, value) or not contains(after, value) or not stated(message, value):
        return False

    old, new = normal(before).split(), normal(after).split()
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    while min(len(old), len(new)) > start and old[-1] == new[-1]:
        old.pop()
        new.pop()
    gone, added = " ".join(old[start:]), " ".join(new[start:])
    return bool(gone and added and stated(reply, gone) and contains(value, added)
                and not contains(after, gone) and not contains(before, added) and not contains(reply, added))
