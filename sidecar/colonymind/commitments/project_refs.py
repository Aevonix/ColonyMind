"""Explicit project references shared by commitment capture and discovery."""
from __future__ import annotations

from functools import lru_cache
import os
import re

LABEL = re.compile(r"\[project:\s*([^\[\]\n]{1,96})\]", re.I)
REPO = re.compile(r"(?<![\w./-])https://github\.com/([\w.-]+/[\w.-]+)(?=[/?#\s)]|$)", re.I)
UNKNOWN = frozenset({"", "n/a", "none", "unknown", "null", "default"})


@lru_cache(maxsize=1)
def _names(raw):
    # Literal names supplied by the operator, never a model's guessed project label.
    names = {name.strip().casefold() for name in raw.split(",") if 3 <= len(name.strip()) <= 96}
    return {name: re.compile(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])") for name in sorted(names)[:64]}


def names():
    return _names(os.environ.get("COLONYMIND_PROJECT_NAMES", ""))


def key(description: str, metadata: dict | None = None) -> str | None:
    """One canonical label, repository slug or operator-supplied name, in that order."""
    text = description.casefold()
    labels = LABEL.findall(text)
    if metadata and "project_id" in metadata:
        value = metadata["project_id"]
        if not isinstance(value, str) or not 1 <= len(value) <= 96:
            return None
        labels.append(value)
    if labels:
        keys = {" ".join(item.casefold().split()) for item in labels}
    else:
        # A repository is more specific than a name, including when the same
        # repository name exists under two different organizations.
        keys = {match.rstrip(".").removesuffix(".git") for match in REPO.findall(text)}
        if not keys:
            keys = {name for name, expression in names().items() if expression.search(text)}
    if len(keys) != 1 or keys & UNKNOWN:
        return None
    return keys.pop()
