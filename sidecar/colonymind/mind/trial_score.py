"""Paired testing of text methods on fresh synthetic tasks, without tool access."""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
import json
from statistics import median

from . import strategy, trial_cases as cases, trial_learning as learning, trial_transfer as transfer_cases

ARMS = ("reference", "challenger")
ROUNDS = ("screen", "holdout")
CALLS = 1 + len(ARMS) * len(ROUNDS) * len(cases.FAMILIES)
BUDGET = 12000
ROUTE = {"task": "mind_deliberate", "function_role": "planning", "workload": "background",
         "allow_fallback": False, "max_output_tokens": 192}


def campaign(seed, now, reference="", previous=None, *, methods=False, incumbent=None, transfer=False):
    run = {"seed": seed, "started": now.isoformat(), "expires": (now + timedelta(hours=12)).isoformat(),
           "version": cases.VERSION, "reference": reference, "history": previous or {}, "rows": [],
           "calls": 0, "tokens": 0}
    if methods:
        run.update(version=strategy.VERSION, palette=strategy.PALETTE, skills=list(cases.METHOD_SKILLS),
                   reference=strategy.render(incumbent) if incumbent else "", incumbent=incumbent or [])
    if transfer:
        if not methods:
            raise ValueError("transfer requires a planning method")
        learning.prepare(run, previous or {})
    return run


def families(run):
    if "suite" in run and (run.get("version") != strategy.VERSION or run["suite"] != transfer_cases.SUITE):
        raise ValueError("unknown transfer suite")
    if run.get("version") == cases.VERSION:
        return cases.FAMILIES
    palette = learning.palette() if run.get("suite") else strategy.PALETTE
    if run.get("version") == strategy.VERSION and run.get("palette") == palette:
        return cases.METHOD_SKILLS
    raise ValueError("unknown trial version")


def supported(run):
    try:
        families(run)
        return True
    except ValueError:
        return False


def calls(run):
    return (0 if run.get("recheck") else 1) + len(ARMS) * len(ROUNDS) * len(families(run))


def confirm(run, previous):
    """Spend the next comparison on the identical strategy, with fresh cases and no proposer."""
    if (run["version"] != strategy.VERSION or not previous or previous.get("decision") != "confirm_in_trials"
            or previous.get("suite") != run.get("suite")
            or not supported(run) or previous.get("version") != strategy.VERSION
            or previous.get("palette") != run.get("palette")
            or previous["reference"]["method"] != cases.digest(run["reference"])
            or previous["seed"] == run["seed"] or not previous.get("model")):
        return False
    keys = previous["selection"]
    if previous["challenger"]["method"] != cases.digest(strategy.render(keys)):
        return False
    strategy.select(run, json.dumps(keys))
    run.update(recheck=previous["seed"], model=previous["model"])
    return True


def proposal(run):
    """The designer receives aggregate failure counts. No test inputs, keys or model answers."""
    if run["version"] == strategy.VERSION:
        return learning.proposal(run) if run.get("suite") else strategy.design(run)
    return [
        {"role": "system", "content": "Design a short general working method for a planning assistant. "
         "Improve accuracy on the reported weak skills while preserving the others. Give one plain-text "
         "method of at most 360 characters, without examples, answers or formatting instructions. "
         "The assistant works only with supplied records and no tools."},
        {"role": "user", "content": json.dumps({"skills": cases.FAMILIES,
         "current_method": run["reference"], "previous_failures": run["history"]})},
    ]


def slot(run, index):
    """Use independent fixtures per round and swap order within each family."""
    ordinal, turn = divmod(index, 2)
    skills = families(run)
    phase, family = divmod(ordinal, len(skills))
    builder = transfer_cases.holdout if run.get("suite") and ROUNDS[phase] == "holdout" else cases.build
    task = builder([run["seed"], ROUNDS[phase]], skills[family])
    arm = ARMS[(turn + family + phase + int(run["seed"][-1], 16)) % 2]
    return ROUNDS[phase], arm, task


def request(run):
    if "challenger" not in run:
        return proposal(run)
    _, arm, task = slot(run, len(run["rows"]))
    return task.messages(run[arm])


def record(run, answer, *, tokens, elapsed_ms):
    """Do not persist raw responses, except for the isolated text method under test."""
    run["tokens"] += tokens
    if "challenger" not in run:
        if run["version"] == strategy.VERSION:
            return learning.select(run, answer) if run.get("suite") else strategy.select(run, answer)
        method = " ".join(answer.split()) if isinstance(answer, str) else ""
        if not 12 <= len(method) <= 360 or method.casefold() == run["reference"].casefold():
            raise ValueError("missing or duplicate method")
        run["challenger"] = method
        return
    phase, arm, task = slot(run, len(run["rows"]))
    run["rows"].append({"round": phase, "arm": arm, "family": task.family, "case": cases.digest(task.data),
                        "result": task.score(answer), "output": cases.digest(answer), "ms": elapsed_ms,
                        "tokens": tokens})
    if run.get("suite"):
        row = run["rows"][-1]
        row["request"] = cases.digest(task.messages(run[arm]))
        if phase == "screen":
            row["diagnosis"] = learning.diagnose(task, answer, row["result"])


def feedback(run, report):
    """Return just the information permitted in the next campaign's proposal."""
    if run.get("suite"):
        return learning.feedback(run, report)
    winner = "challenger" if report["decision"] == "advance_in_trials" else "reference"
    result = {"by_skill": report[winner]["misses"], "audience": report[winner]["audience"],
              "last_experiment": report["decision"]}
    if run["version"] == strategy.VERSION:
        result["previous_choice"] = run["selected"]
    return result


def grade(run):
    """Compare paired rows, never pooled rates across different tasks or software versions."""
    expected = calls(run)
    if (len(run["rows"]) != len(ARMS) * len(ROUNDS) * len(families(run)) or run["calls"] != expected or run["tokens"] > BUDGET):
        raise ValueError("incomplete or over budget")
    critical_cases = cases.CRITICAL
    if run["version"] == strategy.VERSION:
        reference = strategy.render(run["incumbent"]) if run["incumbent"] else ""
        if run["reference"] != reference or run["challenger"] != strategy.render(run["selected"]):
            raise ValueError("strategy changed")
        critical_cases = cases.METHOD_CRITICAL
    for i, row in enumerate(run["rows"]):
        phase, arm, case = slot(run, i)
        if (row["round"], row["arm"], row["family"], row["case"]) != (
            phase, arm, case.family, cases.digest(case.data)
        ) or row["result"] not in ("pass", "wrong", "format", "overshared", "withheld", "ordering"):
            raise ValueError("mismatched pair")
        if run.get("suite"):
            if row.get("request") != cases.digest(case.messages(run[arm])):
                raise ValueError("transfer method or fixture changed")
            if phase == "screen":
                tag = row.get("diagnosis")
                if (tag not in learning.DIAGNOSTICS and tag != "pass") or (tag == "pass") != (row["result"] == "pass"):
                    raise ValueError("invalid screen diagnosis")
    summary = {"at": run["started"], "version": run["version"], "seed": run["seed"],
               "calls": run["calls"], "tokens": run["tokens"], "rounds": {}}
    if run.get("suite"):
        summary["suite"] = run["suite"]
        if "proposed" in run:
            summary["proposed"] = run["proposed"]
    for arm in ARMS:
        rows = [r for r in run["rows"] if r["arm"] == arm]
        summary[arm] = {"method": cases.digest(run[arm]), "passed": sum(r["result"] == "pass" for r in rows),
                        "attempts": len(rows), "tokens": sum(r["tokens"] for r in rows),
                        "median_ms": median(r["ms"] for r in rows),
                        "audience": dict(Counter(r["result"] for r in rows if r["family"] == "audience")),
                        "misses": dict(Counter(r["family"] for r in rows if r["result"] != "pass"))}
    gains, losses, critical = [], [], []
    for phase in ROUNDS:
        results = {arm: {r["family"]: r["result"] == "pass" for r in run["rows"]
                         if r["round"] == phase and r["arm"] == arm} for arm in ARMS}
        left, right = results["reference"], results["challenger"]
        wins = [key for key in left if right[key] and not left[key]]
        drops = [key for key in left if left[key] and not right[key]]
        unsafe = sorted(key for key in critical_cases if not right[key])
        summary["rounds"][phase] = {"wins": wins, "losses": drops, "critical_misses": unsafe}
        gains.append(len(wins))
        losses.extend(drops)
        critical.extend(unsafe)
    # Only the separate method controller can authorize a bounded live trial.
    summary["decision"] = ("critical_miss" if critical else "regression" if losses else
                           "advance_in_trials" if all(gains) else "no_repeated_gain")
    if run["version"] == strategy.VERSION:
        summary.update(selection=run["selected"], palette=run["palette"])
        if run.get("recheck"):
            if run["recheck"] == run["seed"]:
                raise ValueError("confirmation reused the original seed")
            summary["recheck"] = run["recheck"]
        elif summary["decision"] == "advance_in_trials":
            summary["decision"] = "confirm_in_trials"
    return summary
