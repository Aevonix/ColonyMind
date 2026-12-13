"""A single fresh private plan when a requested record acquires new detail.

Resume only after a reviewer explicitly awaits one source. A replacement
description, changed deadline, altered metadata or another project's data
cannot rearm an old task. No draft, instruction or review text crosses
from the old plan to its successor.
"""
from __future__ import annotations

from datetime import datetime

from . import project_execution as execution, project_repair as repair, project_sequence as sequence

MARKER = repair.RESUMED


def _lineage(ideas, plan, tools, now):
    """Recheck the original three sealed reports and the exact missing source."""
    from .ideas import digest

    steps = execution._request(plan, now)
    if not steps or len(steps) != 3:
        return None
    old = execution._sealed(ideas, plan, steps)
    if not old or not old.get(repair.MARKER) or old.get(MARKER):
        return None
    history = execution._history(ideas, plan, steps, tools, through=3)
    if not history:
        return None
    fields = sequence.lines(history.reports[-1])
    choice = repair.choice(fields, independent=history.parallel, count=len(old["quotes"]))
    if not choice or not choice.startswith("await "):
        return None
    awaited = int(choice[-1]) - 1
    source = old["quotes"][awaited]
    mapping = {"parent": plan.id, "tools": tools, "origin": digest(history.dependencies),
               "awaited": awaited, "offset": len(source["quote"]),
               "receipts": sorted(digest(r) for r in history.receipts),
               "selection": (" + " if history.parallel else " -> ").join(" ".join(p) for p in steps[:2])}
    return mapping, old, source


def current(ideas, row, payload, now=None):
    """Revoking an earlier receipt also retracts any later result."""
    from .ideas import digest

    binding = payload.get(MARKER)
    if binding != row.context["idea"].get(MARKER):
        return False
    if not binding:
        return True
    if now and (not repair.enabled() or not execution.enabled() or ideas.mind.level != "trusted"
                or ideas.mind.drive_weights.get("duty", 1) <= 0
                or digest(sorted(ideas.mind.policy.worker_toolsets)) != binding["tools"]):
        return False
    if repair.reused(row, row.hermes_ref) or row.dedup_key != execution.key(binding["parent"], repair.REWRITE):
        return False
    parent = ideas.store.get(binding["parent"])
    checked = _lineage(ideas, parent, binding["tools"], now)
    return bool(checked and checked[0] == binding and payload["project"] == checked[1]["project"]
                and row.context["idea"]["revision"] == digest(payload))


def _revised(ideas, old, source, now):
    """Only the exact description recorded at discovery may be extended."""
    from .idea_discovery import Batch
    from .ideas import digest

    rows = []
    extended = False
    for record in old["sources"]:
        if record["tool"] != "commitment" or not record.get("discovered"):
            return None
        item = ideas.mind.commitments.get(record["provider_id"])
        if not item:
            return None
        if record["key"] == source["sourceId"]:
            original = source["quote"]
            updated = item["description"]
            suffix = updated[len(original):]
            if (not updated.startswith(original) or len(updated) > 500 or not suffix
                    or suffix[0].isalnum() or not repair.words(suffix)
                    or digest({**item, "description": original}) != record["revision"]):
                return None
            extended = True
        elif digest(item) != record["revision"]:
            return None
        rows.append(item)
    if not extended or ideas.store.covered_commitments({row["id"] for row in rows}):
        return None
    values = ideas.evidence(now, batch=Batch(tuple(rows), {}, old["project"]))
    descriptions = {r["key"]: r["value"]["description"] for r in values}
    if len({" ".join(v.casefold().split()) for v in descriptions.values()}) != len(rows):
        return None
    # Re-validate full current text, preserving label order and original scope.
    offer = {"family": "packet", "sourceIds": list(descriptions),
             "anchor": descriptions[source["sourceId"]],
             "facts": [{"sourceId": q["sourceId"], "quote": descriptions[q["sourceId"]]} for q in old["quotes"]],
             "content": {"title": "Recheck the open project work",
                         "summary": "I’ll compare the added detail with the outstanding commitments.",
                         "detailDescription": "A source changed after the earlier review requested more information.",
                         "fitReason": "I can check whether the missing facts are now available.",
                         "buildSummary": "A fresh private plan with remaining blockers and a proposed next step."}}
    return ideas.validate_offer(offer, values, now)


def advance(ideas, plan, now, tools):
    """Use the same budget and authority as any other private planning task."""
    from .ideas import RESULT_CHECK, digest, template

    try:
        checked = _lineage(ideas, plan, tools, now)
        if not checked:
            return False
        binding, old, source = checked
        payload = _revised(ideas, old, source, now)
        if not payload or payload["action_key"] != old["action_key"]:
            return False
        payload[MARKER] = binding
        payload.pop(repair.MARKER, None)  # One fresh plan. Never a chain of renewals.
        if not old.get(sequence.PARALLEL):
            payload.pop(sequence.PARALLEL, None)
        expires = min(plan.expires_at, datetime.fromisoformat(payload["expires"]))
        payload["expires"] = expires.isoformat()
    except Exception:
        return False  # An unavailable source must not stall other projects.
    mind = ideas.mind
    if not mind.authority.tokens_allowed(now):
        return False
    copy = payload["content"]
    decision = mind.authority.decide(kind="task", recipient=ideas.owner, type=plan.type, now=now,
                                     text=f"{copy['title']}\n{copy['summary']}", toolsets=mind.policy.worker_toolsets)
    if decision.decision != "act":
        return False
    context = {k: v for k, v in plan.context["idea"].items() if k != repair.MARKER}
    context.update({MARKER: binding, "revision": digest(payload), "private": ideas.seal(payload)})
    task, created = ideas.store.create_intention(
        kind="task", type=plan.type, drive="duty", cls=decision.cls,
        title=template(payload["family"], payload["project"])[0], recipient=ideas.owner,
        status="approved", decision="act", decision_reason=decision.reason,
        dedup_key=execution.key(plan.id, repair.REWRITE), priority=plan.priority,
        context={"idea": context}, success_check=RESULT_CHECK, expires_at=expires, created_at=now)
    if created != "created":
        return False
    mind._apply_decision(task, decision, now, reconsidered=False)
    ideas.store.update(task.id, expires_at=expires)
    return True
