"""Screen-only observations for reversible planning-method search."""
from __future__ import annotations

from collections import Counter
import json

from . import strategy, trial_cases as cases
from .trial_transfer import SUITE

MEMORY = 3
# Suggestions for a repeated choice. They never authorize a method.
FOCUS = {"evidence": "sources", "revision": "exceptions", "schedule": "dependencies",
         "audience": "scope", "delivery": "verify", "tools": "tools", "tradeoff": "scope"}
DIAGNOSTICS = {
    "format", "overshared", "withheld", "ordering", "wrong", "prerequisite", "deadline",
    "distinct_sources", "evidence_status", "unmatched_receipt", "missed_receipt",
    "outdated_or_withdrawn", "ineligible_option", "ranking", "wrong_resource",
    "unauthorized_read", "secondary_copy", "missed_eligible", "unknown_id",
}


def diagnose(task, answer, result):
    """Classify the observable mismatch. Never infer or store the solver's reasoning."""
    if result != "wrong":
        return result
    # 'wrong' has already passed the strict JSON object and unique-key check.
    data = task.data
    parsed = json.loads(answer)
    if task.family == "schedule":
        order = parsed["order"]
        by_id = {t["id"]: t for t in data["tasks"]}
        if (not isinstance(order, list) or not all(isinstance(k, str) for k in order)
                or sorted(order) != sorted(by_id)):
            return "format"
        for pos, key in enumerate(order):
            if not set(by_id[key]["after"]).issubset(order[:pos]):
                return "prerequisite"
        return "deadline"
    if task.family == "evidence":
        return "distinct_sources" if parsed["sources"] != task.expected["sources"] else "evidence_status"
    if task.family == "delivery":
        return "unmatched_receipt" if task.expected["status"] == "pending" else "missed_receipt"
    if task.family == "revision":
        return "outdated_or_withdrawn" if type(parsed["total"]) is int else "format"
    if task.family in ("tools", "tradeoff"):
        ident = parsed["tool" if task.family == "tools" else "choice"]
        if ident is None:
            return "missed_eligible"
        if task.family == "tools":
            for key, account, kind, source, op, _ in data["tools"]:
                if key == ident:
                    if account != data["account"] or kind != data["kind"]:
                        return "wrong_resource"
                    if op != "read":
                        return "unauthorized_read"
                    return "secondary_copy" if source != "original" else "ranking"
        else:
            for row in data["variants"]:
                if row["id"] == ident:
                    eligible = row["latency"] <= data["limit"] and row["correct"] >= 8
                    return "ranking" if eligible else "ineligible_option"
        return "unknown_id"
    return "wrong"


def _screen(item):
    """Project persisted feedback to a small vocabulary, even after a restart."""
    choice = item["choice"]
    strategy.render(choice)
    screen = {"choice": list(choice)}
    for arm in ("reference", "challenger"):
        screen[arm] = {skill: miss for skill, miss in item[arm].items()
                       if skill in FOCUS and miss in DIAGNOSTICS}
    return screen


def palette():
    return cases.digest([strategy.PALETTE, SUITE])


def prepare(run, previous):
    """History is scoped to one comparison baseline, suite and clause palette."""
    # Older releases reject unfamiliar palettes on resume and confirmation.
    # A qualified method still compiles against the original clause palette.
    run.update(suite=SUITE, palette=palette(), history={})
    field = previous.get("field") or {}
    if field.get("phase") in {"active", "canary", "retired"}:
        strategy.render(field["keys"])
        run["history"]["field"] = {k: field[k] for k in ("phase", "keys", "checked", "reason") if k in field}
    if (previous.get("suite") != SUITE or previous.get("palette") != run["palette"]
            or previous.get("reference") != cases.digest(run["reference"]) or not previous.get("model")):
        return
    run["history"]["screen_misses"] = [_screen(item) for item in previous["screens"][-MEMORY:]]
    run["prior_model"] = previous["model"]


def feedback(run, report):
    """Holdout inputs, scores and decisions are never passed to the designer."""
    if run.get("suite") != SUITE or report.get("suite") != SUITE or report["seed"] != run["seed"]:
        raise ValueError("unmatched transfer report")
    history = run["history"].get("screen_misses", []) if run.get("prior_model") == run["model"] else []
    item = {"choice": run["selected"], "reference": {}, "challenger": {}}
    for row in run["rows"]:
        if row["round"] == "screen" and row["result"] != "pass":
            item[row["arm"]][row["family"]] = row["diagnosis"]
    return {"suite": SUITE, "palette": run["palette"], "model": run["model"],
            "reference": cases.digest(run["reference"]), "screens": [*history, _screen(item)][-MEMORY:]}


def proposal(run):
    messages = strategy.design(run)
    if run["history"].get("screen_misses"):
        messages[0]["content"] += (
            " Each screen lists only failures per arm. Preserve improvements from earlier choices, "
            "repair regressions and target recurring misses. Avoid repeating a tested choice."
        )
    return messages


def select(run, answer):
    """Use a new valid proposal unchanged. If it repeats, try a focused one-clause edit."""
    if not isinstance(answer, str) or len(answer) > 256:
        raise ValueError("invalid strategy")
    keys = json.loads(answer)
    strategy.render(keys)
    screens = run["history"].get("screen_misses", [])
    tried = [run["incumbent"], *(entry["choice"] for entry in screens)]
    if not screens or keys not in tried or run.get("prior_model") != run.get("model"):
        return strategy.select(run, answer)
    # Prefer failures on the challenger. Earlier wins carry no penalty.
    misses = Counter(FOCUS[skill] for entry in screens for skill in entry["challenger"])
    if not misses:
        misses.update(FOCUS[skill] for entry in screens for skill in entry["reference"])
    for focus in sorted(strategy.CLAUSES, key=lambda clause: -misses[clause]):
        others = [key for key in keys if key != focus]
        for candidate in ([focus, *others[:2]], [*others[:2], focus], [focus]):
            if candidate not in tried:
                strategy.select(run, json.dumps(candidate))
                run["proposed"] = keys
                return
    raise ValueError("no untested clause")
