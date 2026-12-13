"""Opt-in owner reads of reviewed project drafts on the existing Ideas surface."""
from __future__ import annotations

from colonymind.config import env_bool

from . import project_execution as execution, project_repair as repair


def enabled():
    return env_bool("COLONYMIND_PROJECT_RESULTS")


def private(row):
    from .ideas import started
    return enabled() and started(row) and execution.protected(row)


def _eligible(ideas, row):
    return bool(row and private(row) and row.expires_at and row.expires_at > ideas.mind.clock())


def recent(ideas):
    """Find recent receipts without publishing started work as proposals or changing discovery."""
    from .ideas import MAX_CARDS

    if not enabled() or not ideas.owner:
        return []
    seen, result = set(), []
    for stage in ideas.store.intentions(types=[execution.TYPE], recipient=ideas.owner, status=["done"], limit=500):
        plan = stage.source_id
        if not plan or plan in seen or stage.dedup_key not in {
                execution.key(plan, repair.FIRST_REVIEW), execution.key(plan, repair.RECHECK)}:
            continue
        seen.add(plan)
        row = ideas.store.get(plan)
        if _eligible(ideas, row):
            released = []
            execution.packet(ideas, row, released=released)
            if len(released) == 4:
                result.append(row)
        if len(result) == MAX_CARDS or len(seen) == 3 * MAX_CARDS:
            break
    return result


def project(ideas, row, *, detail):
    """Only project material released by the same sealed joint review on this read."""
    if not _eligible(ideas, row):
        return ideas.card(row) if detail or not private(row) else None
    parts = []
    card = ideas.card(row, released=parts)
    if len(parts) != 4:
        return card if detail else None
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
