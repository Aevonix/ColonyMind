"""Opt-in owner reads of reviewed project drafts and typed input waits on the existing Ideas surface."""
from __future__ import annotations

import hashlib
import json
import re

from colonymind.config import env_bool

from . import project_execution as execution, project_repair as repair


def enabled():
    return env_bool("COLONYMIND_PROJECT_RESULTS")


def private(row):
    from .ideas import started
    return enabled() and started(row) and execution.protected(row)


def _eligible(ideas, row):
    return bool(row and private(row) and row.expires_at and row.expires_at > ideas.mind.clock())


def _waiting(ideas, plan):
    """Only one bound input receipt alongside a different, independently verified deliverable."""
    from colonymind.commitments import project_refs
    from . import project_sequence as sequence
    from .ideas import digest

    try:
        now = ideas.mind.clock()
        steps = execution._request(plan, now)
        if not steps or not sequence.independent(steps) or steps[0][1] == steps[1][1]:
            return None
        for index in (0, 1):
            task = ideas.store.get_by_dedup_key(execution.key(plan.id, index))
            if (not task or task.type != execution.TYPE or task.source_id != plan.id or task.decision != "act"
                    or task.hermes_kind != "kanban" or task.verified != "hermes_failure"
                    or not execution._bound_input(plan, task)):
                continue
            peer = ideas.store.get_by_dedup_key(execution.key(plan.id, 1 - index))
            if (not peer or peer.status != "done" or peer.decision != "act"
                    or peer.hermes_kind != "kanban" or peer.expires_at != plan.expires_at):
                return None
            # Reopens the sealed peer, original commitments, assignment, tools and their exact revisions.
            current = execution._current(ideas, task, now)
            if not current or task.hermes_ref in current[1].receipts:
                return None
            payload, _ = current
            kind, target = steps[index]
            quote = payload["quotes"][int(target[1:]) - 1]
            source, = (s for s in payload["sources"] if s["key"] == quote["sourceId"])
            row = ideas.mind.commitments.get(source["provider_id"])
            if source["tool"] != "commitment" or not row or digest(row) != source["revision"]:
                return None
            label = project_refs.key(row["description"], row.get("metadata"))
            if not label:
                return None
            item = task.hermes_ref if re.fullmatch(r"t_[0-9a-f]{8}", task.hermes_ref) else ""
            return label, kind.replace("_", " "), item, target, quote["quote"]
    except Exception:
        return None  # No action guidance when a receipt or a source is unavailable.


def _source_wait(ideas, plan):
    """Reopen the same sealed concern that can resume a plan. Never return its prose."""
    from . import project_resume
    from .ideas import digest

    try:
        mind = ideas.mind
        if (not repair.enabled() or not execution.enabled() or not mind.enabled
                or mind.level != "trusted" or mind.drive_weights.get("duty", 1) <= 0
                or not plan.context["idea"].get(repair.MARKER)
                or ideas.store.get(plan.id) != plan):
            return None
        # A successor consumes this wait even if someone restores the old source text.
        if ideas.store.existing_keys({execution.key(plan.id, i) for i in (repair.REWRITE, repair.RECHECK)}):
            return None
        now = mind.clock()
        lineage = project_resume._lineage(ideas, plan, digest(sorted(mind.policy.worker_toolsets)), now)
        if not lineage:
            return None
        binding, payload, target = lineage
        if not all(source["tool"] == "commitment" and source.get("discovered")
                   and ideas.source_current(source, now) for source in payload["sources"]):
            return None
        record, = (s for s in payload["sources"] if s["key"] == target["sourceId"])
        if mind.commitments.get(record["provider_id"])["description"] != target["quote"]:
            return None
        return binding["awaited"] + 1, binding["origin"]
    except Exception:
        return None  # An inaccessible source or missing receipt cannot justify a request.


def _source_request(stage):
    marker = (stage.result_metadata or {}).get(execution.TYPE) if isinstance(stage.result_metadata, dict) else None
    choice = marker.get("repair") if isinstance(marker, dict) else None
    return isinstance(choice, str) and choice.startswith("await ")


def _receipts(ideas):
    """Use the scheduler's bounded plan window when unrelated receipts fill the page."""
    stages = ideas.store.intentions(types=[execution.TYPE], recipient=ideas.owner,
                                     status=["done", "dispatched"], limit=500)
    yield from stages
    if len(stages) == 500 and repair.enabled() and execution.enabled():
        plans = ideas.store.project_window(ideas.owner, ideas.mind.clock())
        keys = {execution.key(p.id, repair.FIRST_REVIEW) for p in plans if p.status == "done"}
        keys.difference_update(stage.dedup_key for stage in stages)
        if keys:
            reviews = ideas.store.intentions(types=[execution.TYPE], recipient=ideas.owner,
                                             status=["done"], dedup_keys=keys, limit=len(keys))
            yield from (stage for stage in reviews if _source_request(stage))


def recent(ideas):
    """Find recent receipts without publishing started work as proposals or changing discovery."""
    from .ideas import MAX_CARDS

    if not enabled() or not ideas.owner:
        return []
    seen, result = set(), []
    for stage in _receipts(ideas):
        plan = stage.source_id
        metadata = stage.result_metadata
        marker = metadata.get(execution.TYPE) if isinstance(metadata, dict) else None
        wait = stage.outcome == "blocked" and isinstance(marker, dict) and marker.get("input_request")
        review = stage.status == "done" and stage.dedup_key in {
            execution.key(plan, repair.FIRST_REVIEW), execution.key(plan, repair.RECHECK)}
        if not plan or plan in seen or not (wait or review):
            continue
        seen.add(plan)
        row = ideas.store.get(plan)
        if _eligible(ideas, row):
            released = []
            source = review and _source_request(stage)
            if review and not source:
                execution.packet(ideas, row, released=released)
            if len(released) == 4 or (wait and _waiting(ideas, row)) or (source and _source_wait(ideas, row)):
                result.append(row)
        if len(result) == MAX_CARDS or len(seen) == 3 * MAX_CARDS:
            break
    return result


def _read_only_project(identity: str, state: str, evidence) -> dict:
    """An owner-only projection identity. Neither digest is an authorization token.

    Recompute from the same verified inputs on list and detail reads. Consumers
    discard old detail when the projection changes, even at the same card ID.
    """
    def fingerprint(value):
        encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(encoded.encode()).hexdigest()

    reference = fingerprint(["project", identity])
    revision = fingerprint([reference, state, evidence])
    return {"reference": reference, "revision": revision, "state": state, "actions": []}


def project(ideas, row, *, detail):
    """Material requires joint review. A wait carries only its original evidence and fixed guidance."""
    if not _eligible(ideas, row):
        return ideas.card(row) if detail or not private(row) else None
    parts = []
    card = ideas.card(row, released=parts)
    if len(parts) != 4:
        waiting = _waiting(ideas, row)
        if not waiting:
            source = _source_wait(ideas, row)
            if not source:
                return card if detail else None
            number, _ = source
            card["project"] = _read_only_project(row.id, "needs_input", source)
            card.pop("result", None)
            card["items"] = []
            card["content"] = {"title": "Input needed · " + card["content"]["title"],
                               "summary": f"Review paused for missing detail in commitment {number} of the original plan."}
            if detail:
                card["content"]["detailDescription"] = (
                    f"Append the missing facts to commitment {number} if you can confirm them. "
                    "Keep its original wording and the other commitments unchanged. "
                    "The drafts still need review.")
            return card
        project, kind, item, target, quote = waiting
        card["project"] = _read_only_project(row.id, "needs_input", waiting)
        card.pop("result", None)
        card["items"] = []
        card["content"] = {"title": "Input needed · " + card["content"]["title"],
                           "summary": "A private draft is blocked. Open the project for the board task."}
        if detail:
            ref = f" ({item})" if item else ""
            card["content"]["detailDescription"] = (
                f"Open the blocked {kind} task{ref} on the private board. "
                f"Check its request against {target} below. If you can confirm the missing detail, "
                "add it as a task comment and unblock that task. Otherwise leave it blocked. "
                "Both drafts still need review. Check the result against your comment.")
            card["items"] = [{"id": "original", "selectable": False, "isSelected": True,
                              "content": {"title": f"{project} · Original commitment {target}", "summary": quote}}]
        return card
    card["project"] = _read_only_project(row.id, "ready_for_review", parts)
    card["content"] = {"title": card["content"]["title"], "summary": "Two reviewed private drafts are ready to read."}
    if not detail:
        card.pop("result", None)
        card["items"] = []
        return card
    card["content"]["detailDescription"] = "Provisional private drafts. Check the facts against the source records before use."
    titles = ("First draft", "Second draft", "Joint review", "Your next step")
    card["items"] = [{"id": f"reviewed-{n}", "selectable": False, "isSelected": True,
                      "content": {"title": title, "summary": part}}
                     for n, (title, part) in enumerate(zip(titles, parts), 1)]
    return card
