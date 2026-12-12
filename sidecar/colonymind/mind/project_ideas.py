"""One owner planning packet for commitments explicitly linked to the same project.

Use the existing discovery queue, budget, lifecycle and action history. A project
reference relates work. It conveys no authority and implies no dependency.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from functools import lru_cache
import os
import re

from colonymind.config import env_bool, env_choice
from colonymind.util.temporal import parse_utc

from . import idea_discovery as discovery
from .ideas import digest

LOOKAHEAD = timedelta(days=14)
MAX_AGE = timedelta(days=30)
LABEL = re.compile(r"\[project:\s*([^\[\]\n]{1,96})\]", re.I)
REPO = re.compile(r"(?<![\w./-])https://github\.com/([\w.-]+/[\w.-]+)(?=[/?#\s)]|$)", re.I)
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
    return context


@lru_cache(maxsize=1)
def _names(raw):
    # Literal names supplied by the operator, never a model's guessed project label.
    names = {name.strip().casefold() for name in raw.split(",") if 3 <= len(name.strip()) <= 96}
    return {name: re.compile(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])") for name in sorted(names)[:64]}


def link(row):
    """A stable project digest, or none on ambiguous or unmarked evidence."""
    text = row["description"].casefold()
    metadata = row.get("metadata") or {}
    labels = LABEL.findall(text)
    if "project_id" in metadata:
        value = metadata["project_id"]
        if not isinstance(value, str) or not 1 <= len(value) <= 96:
            return None
        labels.append(value)
    if labels:
        keys = {" ".join(item.casefold().split()) for item in labels}
    else:
        # A repository is more specific than a name, including when the same
        # repository name exists under two different organizations.
        keys = {match.rstrip(".").removesuffix(".git") for match in REPO.findall(text)}
        if not keys:
            names = _names(os.environ.get("COLONYMIND_PROJECT_NAMES", ""))
            keys = {name for name, expression in names.items() if expression.search(text)}
    if len(keys) != 1 or keys & {"", "n/a", "none", "unknown", "null", "default"}:
        return None
    return digest([row["person_id"], "project", keys.pop()])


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
