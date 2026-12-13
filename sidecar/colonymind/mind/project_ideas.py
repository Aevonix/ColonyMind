"""One owner planning packet for commitments explicitly linked to the same project.

Use the existing discovery queue, budget, lifecycle and action history. A project
reference relates work. It conveys no authority and implies no dependency.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
import os

from colonymind.commitments import project_capture, project_refs
from colonymind.config import env_bool, env_choice
from colonymind.util.temporal import parse_utc

from . import idea_discovery as discovery
from .ideas import digest

SINGLETON_WINDOW = timedelta(minutes=10)
LOOKAHEAD = timedelta(days=14)
MAX_AGE = timedelta(days=30)
TEMPLATE = (
    "Plan the next project step", "I’ll compare the commitments and identify what can move now.",
    "A cited plan with supported dependencies, open blockers and one concrete next step.",
    "List open decisions", "I’ll separate decisions you need to make from work that can continue.",
    "A short list of unresolved decisions and what each would unblock.",
)
GUIDANCE = """
These commitments share a project reference. Propose at most one packet spanning all of them.
Use family "packet", include every source key once and quote one exact excerpt per description
in facts. Each excerpt must distinguish its task. Prefer the full description up to 500 characters.
Offer a private next-step plan and open decisions. Identify an actual shared blocker or useful
order of work. Never invent dependencies or imply work was completed.
If separate handling would be better, return {"offers":[]}.
Use dates in content only when supplied as due_at. Copy just the exact YYYY-MM-DD part, including the year. \
Never spell out or shorten dates. Use no other numbers. In the title, summary and fitReason paraphrase the work. \
Never repeat six consecutive words from a description. Keep the summary to one sentence starting with I’ll and \
ending with a period."""


def synthesis_context(batch):
    """Select one role for a project proposal, any copy repair and their deadlines."""
    context = {"task": "mind_deliberate"}
    if (batch is not None and batch.project
            and env_choice("COLONYMIND_PROJECT_ROLE", ("planning", "reasoning"), "reasoning") == "planning"):
        context["function_role"] = "planning"
        # Binding names are case-sensitive. This hint comes from host policy alone.
        preferred = os.environ.get("COLONYMIND_PROJECT_BINDING", "").strip()
        if preferred:
            context["preferred_binding"] = preferred
    return context


def link(row):
    """A stable project digest, or none on ambiguous or unmarked evidence."""
    key = project_refs.key(row["description"], row.get("metadata"))
    return digest([row["person_id"], "project", key]) if key else None


def eligible_link(row, owner, now):
    text = row.get("description")
    metadata = row.get("metadata") or {}
    if (not owner or row.get("person_id") != owner or row.get("status") != "pending"
            or not isinstance(text, str) or len(text) > discovery.MAX_BYTES
            or not isinstance(metadata, dict) or metadata.get("kind") == "deliverable"):
        return None
    project = link(row)
    if project and discovery.eligibility(row, owner, now, lookahead=LOOKAHEAD, max_age=MAX_AGE) is None:
        return project
    return None


def groups(rows, owner, now):
    """Use the same owner-filtered window. No second listing or search."""
    if not env_bool("COLONYMIND_PROJECT_OWNERSHIP"):
        return {}
    grouped = defaultdict(list)
    for row in rows[:discovery.WINDOW]:
        project = eligible_link(row, owner, now)
        if project:
            grouped[project].append(row)
    return {key: group for key, group in grouped.items() if len(group) >= 2}


def ordinary_rows(rows, owner, now):
    """Give a newly captured undated singleton one short chance to gain a partner.

    Publishing its own offer would consume its action key even if a related
    commitment arrives on the next turn. The project selector always sees
    all rows immediately. A competing earlier deadline cannot take fresh
    project rows along as individual offers. Edits and restarts cannot
    reset the window.
    """
    if not discovery.enabled() or not project_capture.enabled():
        return rows

    def ready(row):
        meta = row.get("metadata")
        if (row.get("source_type") != "cognition" or row.get("due_at") is not None
                or not isinstance(meta, dict) or not meta.get("project_id")
                or not isinstance(meta.get("source_turn"), str) or not meta["source_turn"].strip()):
            return True
        made = parse_utc(row.get("made_at"))
        if made is None or not timedelta(0) <= now - made < SINGLETON_WINDOW:
            return True
        return eligible_link(row, owner, now) is None

    return [row for row in rows[:discovery.WINDOW] if ready(row)]


def current(project, row, owner, now):
    return (env_bool("COLONYMIND_PROJECT_OWNERSHIP") and discovery.enabled()
            and eligible_link(row, owner, now) == project)


def _priority(row):
    due = parse_utc(row.get("due_at"))
    return due is None, due, -int(row.get("priority") or 0), row.get("made_at") or "", row["id"]


def choose(groups, *, owner, now, meta, covered, actions, ordinary):
    """A nearer ordinary deadline wins. New work wins over a delayed retry."""
    state = meta.get("discovery") or {}
    seen = set(state.get("seen", ()))
    candidates = []
    for project, group in groups.items():
        by_description = {}
        for row in sorted(group, key=_priority):
            if row["id"] not in covered and not (actions and actions.intersection(discovery.action_keys(owner, row))):
                by_description.setdefault(" ".join(row["description"].casefold().split()), row)
        distinct = tuple(by_description.values())
        for start in range(0, len(distinct) - 1, discovery.BATCH_SIZE):
            rows = distinct[start:start + discovery.BATCH_SIZE]
            batch = discovery.Batch(rows, {"selected": len(rows), "project_members": len(rows)}, project)
            stamp, = batch.revisions()
            retry = parse_utc(state.get("failed", {}).get(stamp))
            if stamp in seen or (retry and retry > now):
                continue
            candidates.append(((bool(retry), _priority(rows[0]), project), batch))
            if not retry:
                break
    if not candidates:
        return ordinary
    (retry, priority, _), best = min(candidates, key=lambda item: item[0])
    if ordinary.rows:
        due = parse_utc(ordinary.rows[0].get("due_at"))
        if retry or (due and (priority[1] is None or due < priority[1])):
            return ordinary
    return best


def assemble(offer, sources, route, response):
    """Fill a redundant title before full packet validation and copy repair.

    When configured for a particular planner, keep the historical acceptance
    criteria for fallback answers. Neither the model nor its prose sets the route.
    """
    if (len(sources) < 2 or not sources[0].get("project")
            or not env_bool("COLONYMIND_PROJECT_SOURCE_ANCHOR")):
        return offer
    preferred = route.get("preferred_binding")
    if preferred and getattr(response, "binding", None) != preferred:
        return offer
    return {**offer, "anchor": sources[0]["value"]["description"]}


def check_offer(offer, sources, chosen):
    """A joint packet must cover the whole bounded set with actual description excerpts."""
    if not sources or not sources[0].get("project"):
        return None
    project = sources[0]["project"]
    if (offer["family"] != "packet" or len(chosen) != len(sources) or len(chosen) < 2
            or any(s.get("project") != project or s["tool"] != "commitment" for s in chosen)):
        raise ValueError("partial_project")
    facts = offer.get("facts")
    descriptions = {s["key"]: s["value"]["description"] for s in chosen}
    if not isinstance(facts, list) or len(facts) != len(descriptions):
        raise ValueError("unsubstantiated_project")
    cited = set()
    for fact in facts:
        if not isinstance(fact, dict):
            raise ValueError("unsubstantiated_project")
        key, quote = fact.get("sourceId"), fact.get("quote")
        description = descriptions.get(key)
        if not description or key in cited or not isinstance(quote, str) or quote not in description:
            raise ValueError("unsubstantiated_project")
        if quote != description:
            others = (text for other, text in descriptions.items() if other != key)
            if len(quote.strip()) < 8 or any(quote.casefold() in text.casefold() for text in others):
                raise ValueError("unsubstantiated_project")
        cited.add(key)
    return project
