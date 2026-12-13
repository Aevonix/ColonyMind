"""A small language of composable research heuristics. No generated prose is executable."""
from __future__ import annotations

import json

from .trial_cases import digest

# The planner can choose and order these clauses. Their exact text is also the
# text under test. A change forces a new comparison before use.
CLAUSES = {
    "scope": "Filter to the permitted audience, scope and resources before ranking any options.",
    "sources": "Check original sources, discard superseded evidence and count independent support.",
    "dependencies": "Work from prerequisites to the smallest ready step, rechecking after each change.",
    "exceptions": "Test the tempting answer against exceptions, withdrawals and conflicting records.",
    "tools": "Choose the least costly permitted read that can establish the required fact.",
    "verify": "Require matching identifiers and an observable success criterion before claiming success.",
}
PALETTE = digest(CLAUSES)
VERSION = 2


def render(keys):
    if (not isinstance(keys, list) or not 1 <= len(keys) <= 3
            or any(not isinstance(k, str) or k not in CLAUSES for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("invalid method")
    return " ".join(CLAUSES[k] for k in keys)


def design(run):
    return [
        {"role": "system", "content": "Select an improved research planning method. Choose one to three "
         "different clause ids in priority order to address weak skills while preserving the others. "
         "Try a sequence different from the current and last rejected methods. Return only a JSON array of ids."},
        {"role": "user", "content": json.dumps({"clauses": CLAUSES, "skills": run["skills"],
         "current": run["incumbent"], "previous_failures": run["history"]})},
    ]


def select(run, answer):
    if not isinstance(answer, str) or len(answer) > 256:
        raise ValueError("invalid strategy")
    keys = json.loads(answer)
    method = render(keys)
    if keys == run["incumbent"]:
        raise ValueError("duplicate strategy")
    run.update(challenger=method, selected=keys)


def signature(reply):
    attrs = ("model_id", "model_revision", "config_revision", "function_role", "binding")
    return digest([getattr(reply, name, "") for name in attrs])
