"""Preserve a research proposal's concrete steps across ticks and restarts.

Reuse the existing goal plan queue. Only a list of short strings can supply
the outline. Routing, grants, checks and evidence identities come from code.
A missing prerequisite stops a dependent plan, never an automatic replay.
"""
from __future__ import annotations

from colonymind.config import env_bool

from . import research_replication as replication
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


def guidance(max_tasks):
    if max_tasks >= 3 and replication.enabled():
        return (f"{SEQUENCE_GUIDANCE} For multi-run research, phrase goal.description as a specific "
                f"question with a short checkable answer. Plan at most {max_tasks - 1} runs. "
                "The system reserves one further run for an independent source check.")
    return SEQUENCE_GUIDANCE


def step_policy(item):
    return {key: item[key] for key in (research_review.EVIDENCE_VERSION, replication.ROLE) if key in item}


def replica(context):
    return (context or {}).get(replication.ROLE) == replication.CHECK


def from_proposal(candidate, proposal, tasks, check, *, max_tasks=None):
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
    # Do not import arbitrary plan dictionaries or a worker-supplied effect.
    plan = [
        {"kind": KIND, "title": step.strip(), "body": first.strip() if index == 0 else step.strip(),
         "success_check": {"kind": "result_field", "field": "finding"}}
        for index, step in enumerate(steps)
    ]
    if replication.enabled():
        goal = proposal.get("goal")
        question = goal.get("description") if isinstance(goal, dict) else ""
        if not isinstance(question, str) or not question.strip():
            topic = getattr(candidate, "topic", "") or ""
            question = f"{topic[:600]} {steps[-1]}".strip()
        result = replication.extend(plan, question.strip()[:1000], max_tasks if max_tasks is not None else tasks)
    else:
        result = {"plan": plan}
    if replication.ROLE in plan[0] or env_bool("COLONYMIND_RESEARCH_REQUIRE_EVIDENCE"):
        for item in plan:
            item[research_review.EVIDENCE_VERSION] = 1
    return result


REVISE = "invalid_research_outline"
REVISION_NOTE = ("The research outline was inconsistent. Give distinct short steps, one per run, "
                 "with the same count in goal.tasks and the steps_done check.")


def for_goal(candidate, proposal, tasks, check, *, max_tasks, may_adopt):
    """Keep explicit, rejected outlines out of the open-ended goal fallback."""
    plan = from_proposal(candidate, proposal, tasks, check, max_tasks=max_tasks)
    steps = proposal.get("steps")
    if (plan or not may_adopt or not steps or candidate.type != "research" or candidate.parent_goal_id
            or candidate.drive != "curiosity" or not replication.enabled()):
        return plan
    if isinstance(steps, list):
        count = check.get("count")
        if len(steps) == tasks == 1 and type(count) is int and check == {"kind": "steps_done", "count": 1}:
            return plan
        # Strengthen only a too-small completion count. The ordinary validator
        # still decides whether the steps fit, and reserves any independent run.
        if (check.get("kind") == "steps_done" and type(count) is int
                and 0 < count < len(steps) <= tasks and set(check) == {"kind", "count"}):
            exact = {"kind": "steps_done", "count": len(steps)}
            repaired = from_proposal(candidate, proposal, tasks, exact, max_tasks=max_tasks)
            if repaired:
                return {"success_check": exact, **repaired}
    return {REVISE: True}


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


def conclusion(plan, steps):
    """Select the original conclusion only after its independent check is still valid."""
    if not sequential(plan) or len(plan) != len(steps):
        return None
    review = research_review.checkpoint(plan, steps)
    if len(review["accepted"]) != len(plan):
        return None
    if "replication" in review:
        return steps[-2] if review["replication"] == replication.CORROBORATED else None
    return steps[-1]


def brief(goal, plan, index, steps):
    item = plan[index]
    if replica(item):
        # No prior answer, locator, step references or worker reports in this task.
        return task_body(
            description=("Independently investigate using a fresh primary source or a distinct test. "
                         "Do not use prior reports, conversation history or recalled answers as evidence. "
                         + replication.INSTRUCTIONS.format(question=item["body"])),
            drive=goal.drive, concern="", evidence=[f"goal:{goal.id}"])
    review = ("Check previous findings against the sources. Address reported gaps within this step. "
              "Identify contradictions or independent support. " if index else "")
    if index == len(plan) - 1:
        review += "Conclude the overall research question. State what remains unsettled. "
    if plan[index].get(research_review.EVIDENCE_VERSION):
        review += "A finding requires a separate evidence line. Do not repeat the claim as its own support. "
    instructions = ("Report distinct progress in these lines:\n"
                    "finding: <specific result>\nevidence: <source and locator or reproducible observation>\n"
                    "gap: <material uncertainty, or none>\n"
                    "If evidence is missing, omit the finding and report the blocker.")
    if item.get(replication.ROLE) == replication.PRIMARY:
        instructions = replication.INSTRUCTIONS.format(question=item["question"])
    return task_body(
        description=f"Research step {index + 1} of {len(plan)}. {item['body']}\n{review}{instructions}",
        drive=goal.drive, concern=goal.description[:180],
        evidence=[f"goal:{goal.id}", *(f"step:{row.id}" for row in steps)],
        context=research_review.handoff(steps))
