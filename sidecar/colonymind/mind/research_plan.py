"""Preserve a research proposal's concrete steps across ticks and restarts.

Reuse the existing goal plan queue. Only a list of short strings can supply
the outline. Routing, grants, checks and evidence identities come from code.
A missing prerequisite stops a dependent plan, never an automatic replay.
"""
from __future__ import annotations

import json
import re

from .drives import task_body

KIND = "research_sequence"
MAX_BRIEF = 2400
MAX_HANDOFF = 480
SEQUENCE_GUIDANCE = (
    'For multi-run research only, use exactly one short step per requested run (under 300 '
    'characters each). The body covers only the first run. Each run must report a finding with '
    'evidence. Set goal.tasks to the exact number of steps. Use {"kind":"steps_done","count":N} '
    'for goal.success_check, replacing N with that same number. The per-run success_check is '
    '{"kind":"result_field","field":"finding"}.'
)


def from_proposal(candidate, proposal, tasks, check):
    steps = proposal.get("steps")
    if (candidate.type != "research" or candidate.parent_goal_id or candidate.drive != "curiosity"
            or not isinstance(steps, list) or not 2 <= len(steps) <= tasks
            or not all(isinstance(s, str) and 0 < len(s.strip()) <= 300 for s in steps)
            or len({s.strip().casefold() for s in steps}) != len(steps)
            or check.get("kind") != "steps_done" or type(check.get("count")) is not int
            or check["count"] != len(steps)):
        return {}
    first = proposal.get("body")
    if not isinstance(first, str) or not 0 < len(first.strip()) <= MAX_BRIEF:
        return {}
    # Do not import arbitrary plan dictionaries or a worker-supplied effect.
    return {"plan": [
        {"kind": KIND, "title": step.strip(), "body": first.strip() if index == 0 else step.strip(),
         "success_check": {"kind": "result_field", "field": "finding"}}
        for index, step in enumerate(steps)
    ]}


def sequential(plan):
    return isinstance(plan, list) and bool(plan) and all(
        isinstance(item, dict) and item.get("kind") == KIND for item in plan)


def finding(row):
    """An empty report label or a later negative verdict is not a prerequisite."""
    if (row.status != "done" or row.outcome != "done" or row.verified not in {"check", "owner"}
            or row.verdict in {"wrong", "not_useful", "dismissed"}):
        return ""
    return report(row.result, (row.result_metadata or {}).get("result"))


def report(summary, result):
    """A worker must supply a finding, not merely repeat a field label."""
    text = (summary or "").strip()
    if not isinstance(result, dict) and text.startswith("{"):
        try:
            result = json.loads(text)
        except ValueError:
            return ""
    if isinstance(result, dict) and "finding" in result:
        value = result["finding"]
    else:
        match = re.search(r"(?im)^[ \t]*(?:[-*] )?[*_]*finding[*_]*[ \t]*[:=][* \t]*([^\r\n]+)", text)
        value = match.group(1) if match else ""
    if not isinstance(value, str):
        return ""
    normalized = value.strip(" \t\n\r*_.`'\"").casefold()
    if normalized in {"", "null", "none", "n/a", "unknown", "false", "blocked"} or normalized.startswith("<"):
        return ""
    return value.strip()[:MAX_HANDOFF]


def progress(plan, steps):
    """Return the next index, or None on incomplete evidence, a gap or completion."""
    if len(steps) >= len(plan):
        return None
    for index, row in enumerate(steps):
        if (row.context or {}).get("plan_step") != index or not finding(row):
            return None
    return len(steps)


def satisfied(plan, steps):
    return len(steps) == len(plan) and all(
        (row.context or {}).get("plan_step") == index and finding(row)
        for index, row in enumerate(steps))


def brief(goal, plan, index, steps):
    prior = [f"Step {n + 1} ({row.id}): {finding(row)}" for n, row in enumerate(steps)]
    return task_body(
        description=(f"Research step {index + 1} of {len(plan)}. {plan[index]['body']}\n"
                     "Check sources. On its own line report finding: followed by the result with evidence. "
                     "If the evidence is missing, report the blocker instead."),
        drive=goal.drive, concern=goal.description[:180],
        evidence=[f"goal:{goal.id}", *(f"step:{row.id}" for row in steps)],
        context="\n".join(prior[-3:]))
