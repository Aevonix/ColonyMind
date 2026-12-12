"""Reserve a separate worker check for newly adopted research goals.

Compare the two actual task reports rather than asking the worker for a verdict.
A separate task and a different reported source can corroborate an answer.
Neither proves the reported source exists or that two publishers are independent.
"""
from __future__ import annotations

import re
import unicodedata
from urllib.parse import urlsplit

from colonymind.config import env_bool

ROLE = "research_replication"
CHECK = "replicate"
PRIMARY = "claim"
PROVISIONAL = "provisional"
CORROBORATED = "corroborated"
REASONS = {
    "unresolved": "independent check inconclusive",
    "same_source": "no distinct source",
    "same_run": "no distinct worker receipt",
    "conflict": "independent reports disagree",
}
INSTRUCTIONS = (
    "Answer this specific question: {question}\n"
    "Report the shortest exact answer on the finding line. Use ISO dates, a number with units, "
    "yes or no, or a short name as appropriate. Give a precise source on the evidence line. "
    "Use a full web URL or a stable record, file or test identifier before the vertical bar. "
    "After the bar give the page, section, line, or reproducible measurement. "
    "If you cannot establish the answer, report the gap without guessing.\n"
    "finding: <short answer>\nevidence: <source identifier> | <locator or observation>\n"
    "gap: <material uncertainty, or none>"
)


def enabled():
    return env_bool("COLONYMIND_RESEARCH_REPLICATION")


def extend(plan, question, limit):
    """Mark every working note as private to the sequence. Never enlarge the configured budget."""
    for item in plan:
        item[ROLE] = "collect"
    if len(plan) >= limit:
        plan[-1].update({ROLE: PROVISIONAL, "question": question})
        return {"plan": plan}
    plan[-1].update({ROLE: PRIMARY, "question": question})
    plan.append({"kind": plan[-1]["kind"], ROLE: CHECK, "title": "Independently check the answer",
                 "body": question, "success_check": {"kind": "result_field", "field": "finding"}})
    # The ordinary steps_done verifier must count the independent run too.
    return {"plan": plan, "tasks": len(plan), "success_check": {"kind": "steps_done", "count": len(plan)}}


def _answer(value):
    """Ignore text presentation. Keep signs, decimal points and case-sensitive units."""
    value = unicodedata.normalize("NFC", " ".join(value.split())).strip(" *_\x60").removesuffix(".").strip(" *_\x60")
    if not value or len(value) > 200 or not any(c.isalnum() for c in value):
        return ""
    return value if any(c.isdigit() for c in value) else value.casefold()


def _source(evidence):
    """A different URL fragment, page, test argument or query is not another publisher."""
    identifier, _, locator = evidence.partition("|")
    name = identifier.strip(" *_\x60")
    if not name or not re.search(r"\w", locator) or "|" in locator:
        return ""
    if locator.strip(" *_\x60.").casefold() in {"none", "n/a", "unknown", "missing", "no evidence"}:
        return ""
    if locator.lstrip().startswith("<") or name.startswith("<"):
        return ""
    if "://" in name:
        try:
            url = urlsplit(name)
            host = (url.hostname or "").lower().removeprefix("www.").rstrip(".")
        except ValueError:
            return ""
        if url.scheme not in ("https", "http") or "." not in host or any(c.isspace() for c in host):
            return ""
        return host
    key = " ".join(re.findall(r"[^\W_]+", re.split("[?#]", name.casefold())[0]))
    return "" if len(key) < 3 or key in {"none", "unknown", "missing", "no source", "no evidence"} else key


def compare(earlier, claim, report, receipt):
    """Require a distinct bound task and independent support for a single specific answer."""
    if not earlier or (earlier[-1].context or {}).get(ROLE) != PRIMARY or not claim:
        return "prerequisite_lost"
    if (not receipt or not receipt.strip() or not earlier[-1].hermes_ref
            or any((row.hermes_ref or "").strip() == receipt.strip() for row in earlier)):
        return "same_run"
    if report.gap or claim.gap:
        return "unresolved"
    first, second = _answer(claim.finding), _answer(report.finding)
    left, right = _source(claim.evidence), _source(report.evidence)
    if not all((first, second, left, right)):
        return "unresolved"
    if left == right:
        return "same_source"
    if first != second:
        return "conflict"
    return CORROBORATED
