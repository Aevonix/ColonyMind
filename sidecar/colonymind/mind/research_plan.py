"""Preserve a research proposal's concrete steps across ticks and restarts.

Reuse the existing goal plan queue. Only a list of short strings can supply
the outline. Routing, grants, checks and evidence identities come from code.
A missing prerequisite stops a dependent plan, never an automatic replay.
"""
from __future__ import annotations

from colonymind.config import env_bool

from . import research_review
from .drives import task_body

KIND = "research_sequence"
MAX_BRIEF = 2400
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
    # Snapshot the contract once. Later configuration changes apply to new plans only.
    policy = {research_review.EVIDENCE_VERSION: 1} if env_bool("COLONYMIND_RESEARCH_REQUIRE_EVIDENCE") else {}
    # Do not import arbitrary plan dictionaries or a worker-supplied effect.
    return {"plan": [
        {"kind": KIND, "title": step.strip(), "body": first.strip() if index == 0 else step.strip(),
         "success_check": {"kind": "result_field", "field": "finding"}, **policy}
        for index, step in enumerate(steps)
    ]}


def sequential(plan):
    return isinstance(plan, list) and bool(plan) and all(
        isinstance(item, dict) and item.get("kind") == KIND for item in plan)


def finding(row):
    """Read only current, successful results."""
    result = research_review.accepted(row)
    return result.finding[:research_review.HANDOFF] if result else ""


def report(summary, result):
    parsed = research_review.read(summary, result)
    return parsed.finding[:research_review.HANDOFF] if parsed.usable else ""


def progress(plan, steps):
    """Return the next index, or None on incomplete evidence, a gap or completion."""
    if len(steps) >= len(plan):
        return None
    count = len(research_review.checkpoint(plan, steps)["accepted"])
    return count if count == len(steps) else None


def satisfied(plan, steps):
    return len(steps) == len(plan) == len(research_review.checkpoint(plan, steps)["accepted"])


def brief(goal, plan, index, steps):
    review = ("Check previous findings against the sources. Address reported gaps within this step. "
              "Identify contradictions or independent support. " if index else "")
    if index == len(plan) - 1:
        review += "Conclude the overall research question. State what remains unsettled. "
    if plan[index].get(research_review.EVIDENCE_VERSION):
        review += "A finding requires a separate evidence line. Do not repeat the claim as its own support. "
    return task_body(
        description=(f"Research step {index + 1} of {len(plan)}. {plan[index]['body']}\n"
                     f"{review}Report distinct progress in these lines:\n"
                     "finding: <specific result>\nevidence: <source and locator or reproducible observation>\n"
                     "gap: <material uncertainty, or none>\n"
                     "If evidence is missing, omit the finding and report the blocker."),
        drive=goal.drive, concern=goal.description[:180],
        evidence=[f"goal:{goal.id}", *(f"step:{row.id}" for row in steps)],
        context=research_review.handoff(steps))
