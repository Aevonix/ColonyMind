"""Optional two-part private projects and a separate challenge of their results.

No generated graph or worker message can extend the sequence. Only the
planner selects templates. Their order, evidence and scope are frozen before
the first handoff. The last task always checks both parts.
"""
from __future__ import annotations

import json
import re

from colonymind.config import env_bool

MARKER = "project_sequence"
PARALLEL = "project_parallel"
REVIEW = "review"
INDEPENDENT_REVIEW = (REVIEW, "independent")
HINT = (
    "Only if a second distinct deliverable depends on the first, you may instead use one line like "
    "'next_private: checklist S1 -> test_plan S2'. Cite both target labels in result. "
    "Both must be achievable with these excerpts. A separate task will check the pair."
)
PARALLEL_HINT = (
    "If two distinct useful deliverables can each be prepared from these excerpts without the other, "
    "use one line like 'next_private: checklist S1 + test_plan S2'. Cite both targets in result. "
    "Use -> only for a dependency. A separate task checks both deliverables."
)
REVIEW_FIELDS = ("status", "claim 1", "claim 2", "reason", "next")


def enabled():
    return env_bool("COLONYMIND_PROJECT_SEQUENCE")


def parallel_enabled():
    return env_bool("COLONYMIND_PROJECT_PARALLEL")


def independent(steps):
    return len(steps) == 3 and steps[-1] == INDEPENDENT_REVIEW


def steps(request, result, templates, *, allow_pair, allow_parallel=False):
    """Reject ambiguous plans in full. A single selection retains its original meaning."""
    parallel = "+" in request
    if parallel and (not allow_parallel or "->" in request):
        return ()
    parts = request.split("+" if parallel else "->")
    if len(parts) != 1 and not (allow_pair and len(parts) == 2):
        return ()
    selected = []
    for part in parts:
        words = part.split()
        if len(words) != 2 or words[0] not in templates or not re.fullmatch(r"S[1-9]", words[1]):
            return ()
        if not re.search(rf"\b{words[1]}\b", result):
            return ()
        selected.append(tuple(words))
    if len(selected) == 2:
        if selected[0][0] == selected[1][0]:
            return ()
        selected.append(INDEPENDENT_REVIEW if parallel else (REVIEW, "both"))
    return tuple(selected)


def lines(summary):
    """Typed one-line fields, without the planner's arbitrary prose."""
    fields = {}
    for line in summary.splitlines():
        if not line.strip():
            continue
        name, _, value = line.partition(":")
        name, value = name.strip().casefold(), value.strip()
        if not value or name in fields or value.startswith("<"):
            return {}
        fields[name] = value
    return fields


def content(report, template):
    fields = lines(report)
    return {label: fields[label] for label in template}


def instructions(kind, target, template, prior):
    if kind == REVIEW:
        relation = ("each can stand on its own" if target == INDEPENDENT_REVIEW[1]
                    else "the second uses the first correctly")
        return [
            "Challenge both private deliverables. Check whether each is supported by its target "
            f"and {relation}. Look for contradictions and missing inputs. "
            "Use concern for any gap. Your report goes to the owner for a decision.",
            "result: <review title>", "status: <consistent or concern>",
            "claim 1: <copy a distinctive exact phrase from part 1, at least eight characters>",
            "claim 2: <copy a distinctive exact phrase from part 2, at least eight characters>",
            "reason: <explain the judgment from both claims and source evidence>",
            "next: <one specific next action or question for the owner>",
        ]
    first, second = template
    return [
        f"Produce a usable private {kind.replace('_', ' ')} for {target} now. "
        "Do not claim any outside action. If information is missing, block with the reason.",
        "result: <specific title>", f"{first}: <concrete content>", f"{second}: <concrete content>",
        *(["Build on part 1. Give new content. Include this extra line once:",
           "uses: <copy an exact phrase of at least eight characters from part 1>"] if prior else []),
    ]


def records(parts):
    return [json.dumps({"part": n, **part}, ensure_ascii=False) for n, part in enumerate(parts, 1)]


def _contains(quote, part):
    return any(quote in value for value in part["content"].values())


def check(kind, fields, parts):
    """Check exact claim attribution, never infer a review from a worker's success status."""
    if not parts:
        return None
    if kind == REVIEW:
        if fields.get("status") not in {"consistent", "concern"}:
            return "judgment"
        if any(len(fields.get(k, "")) < 12 for k in ("reason", "next")):
            return "judgment"
        for i, part in enumerate(parts):
            quote = fields.get(f"claim {i + 1}", "")
            if len(quote) < 8 or not _contains(quote, part) or _contains(quote, parts[1 - i]):
                return "claim"
    else:
        quote = fields.get("uses", "")
        if len(quote) < 8 or not _contains(quote, parts[0]):
            return "dependency"
        prior = {v.casefold() for v in parts[0]["content"].values()}
        if any(v.casefold() in prior for k, v in fields.items() if k != "uses"):
            return "dependency"
    return None


def blocker(text, kind):
    """A worker failure never forwards arbitrary task or exception text."""
    label = kind.replace("_", " ")
    return (f"{text}\n\nPrivate {label} needs review. Check the project commitments for missing inputs "
            "before using either deliverable.")


def packet(text, reports, *, released=None):
    """A concern withholds the drafts. Only the owner sees the next decision."""
    review = lines(reports[-1])
    if review["status"] == "concern":
        return f"{text}\n\nReview needs a decision. {review['reason']}\nOwner question or next step: {review['next']}"
    parts = [*reports[:-1], "Review: " + review["reason"], "Owner next step: " + review["next"]]
    packet = "\n\n".join([text, *parts])
    if released is not None:
        released.extend(parts)
    return packet
