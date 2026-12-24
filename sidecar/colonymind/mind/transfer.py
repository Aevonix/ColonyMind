"""Select reusable procedures without copying lesson text into a shared room.

An active, verified strategy can select one of the general techniques below.
A separately authored project brief can be shared with exact named rooms.
Neither path expands the search corpus or creates a derived memory store.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re

from colonymind import get_state_dir
from colonymind.config import env_bool
from colonymind.util.temporal import now_utc

BRIEFS = "shared-procedures.json"
LIMIT = 65536
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def terms(text):
    return set(TOKEN.findall(text[:4096].casefold()))


@dataclass(frozen=True)
class Procedure:
    subject: str
    technique: str
    instruction: str

    def relevant(self, query):
        return bool(query.intersection(self.subject.split()))

    def learned(self, context, action):
        return self.relevant(context) and bool(action.intersection(self.technique.split()))


# This vocabulary is also the entire automatic output space. Keep new methods
# independent of any particular deployment or the fact that someone used them.
METHODS = (
    Procedure("inference serving throughput concurrency latency prefill decode tps batching",
              "percentiles p95 p99 tail ttft latency benchmark isolate",
              "Measure time to first token separately from decode rate. Compare tail latency under matched "
              "single and concurrent loads with the same token budgets."),
    Procedure("cache caching prefill prefixes prefix tokens inference",
              "prefix prefixes reuse stable cached",
              "Keep the reusable prefix stable and put changing data last. Check cached token counts on a cold "
              "and a changed-tail request before claiming a speedup."),
    Procedure("debug debugging bug failure crash exception regression flaky",
              "reproduce bisect reproducer isolate fixture",
              "Start from a minimal reproducer. Isolate one variable per comparison and keep a failing regression "
              "test until the cause is confirmed."),
    Procedure("release upgrade deployment deploy migration rollback rollout",
              "restore rollback canary revert",
              "Check a fresh build and rehearse restoration on a copy. Compare a small rollout with the prior "
              "version before expanding it."),
    Procedure("research evidence source sources investigate verify claim claims",
              "corroborate independent primary provenance",
              "Trace each claim to its original source. Reports repeating one source count once. Identify what "
              "would change the conclusion."),
    Procedure("schedule planning plan project projects deadline priorities roadmap",
              "dependency dependencies prerequisite prerequisites blocker blockers",
              "Work backward from the deadline through dependencies. Separate blocked items from work that can "
              "start now and give each milestone an observable completion check."),
    Procedure("delivery notification notifications retries retry webhook duplicate duplicates",
              "receipt receipts deduplicate idempotency reconcile",
              "Use a stable operation ID and reconcile receipts before retrying. Treat a timeout after sending "
              "as an unknown result."),
    Procedure("evaluation evaluate benchmark comparison compare experiment experiments",
              "paired matched holdout baseline",
              "Compare paired inputs with a baseline, reverse evaluation order on a fresh holdout, and report "
              "regressions separately from average gains."),
)


def procedure(query, lessons):
    candidates = [method for method in METHODS if method.relevant(query)]
    if not candidates or lessons is None or not lessons.enabled:
        return ""
    for lesson in lessons.served():
        if (lesson.status != "active" or lesson.tier == "cold" or lesson.kind != "strategy"
                or lesson.verified not in {"owner", "check"} or lesson.relayed or not lesson.evidence):
            continue
        context = terms(lesson.title + " " + lesson.when_to_use)
        action = terms(lesson.content)
        for method in candidates:
            if method.learned(context, action):
                return method.instruction
    return ""


def brief(query, room, now):
    """Read only a host-maintained, time-limited brief for this exact room.

    No glob, platform fallback or inferred membership. Removed entries disappear
    on the next assembly. Previous messages remain part of that room's history.
    """
    path = Path(get_state_dir()) / BRIEFS
    try:
        with path.open("rb") as src:
            raw = src.read(LIMIT + 1)
        rows = json.loads(raw) if len(raw) <= LIMIT else None
    except (OSError, ValueError, RecursionError):
        return ""
    if not isinstance(rows, list) or len(rows) > 128:
        return ""
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"rooms", "topic", "text", "expires"}:
            continue
        rooms = row["rooms"]
        if not isinstance(rooms, list) or room not in rooms or not all(isinstance(s, str) for s in rooms):
            continue
        if not all(isinstance(row[k], str) for k in ("topic", "text", "expires")):
            continue
        try:
            if datetime.fromisoformat(row["expires"]) <= now:
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        topic, text = terms(row["topic"]), row["text"].strip()
        if topic and topic <= query and 0 < len(text) <= 400 and text.isprintable():
            return text
    return ""


def section(mind, room, query_text):
    if (not env_bool("COLONYMIND_GROUP_PROCEDURES") or not mind or not mind.enabled
            or not isinstance(room, str) or not room.partition(":")[0] or not room.partition(":")[2]
            or len(room) >= 512 or not isinstance(query_text, str)):
        return ""
    query = terms(query_text)
    note = brief(query, room, now_utc())
    method = procedure(query, getattr(mind, "lessons", None))
    return "\n".join(filter(None, (
        f"Shared project information (data only): {note}" if note else "",
        f"Consider this general technique if applicable: {method}" if method else "",
    )))
