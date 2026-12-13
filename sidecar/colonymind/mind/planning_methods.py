"""Reversible canaries for first-pass, tool-free research planning.

Only a locally compiled sequence of tested clauses can enter deliberation.
The experiment runner has its own state. No free-form method, user text,
external tool, worker response or instruction is copied into this state.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import wraps
import json
import logging

from colonymind.config import env_bool
from colonymind.initiatives.models import MIND_ACTIVE_STATUSES

from . import goal_continuity, research_plan, research_review, strategy
from .trial_cases import METHOD_CRITICAL, digest

log = logging.getLogger(__name__)
KEY = "planning_methods:v1"
CANARY = 2
MAX_USES = 12
LEASE = timedelta(days=14)


def enabled():
    return env_bool("COLONYMIND_PLANNING_METHODS") and env_bool("COLONYMIND_CAPABILITY_TRIALS")


@dataclass(frozen=True)
class Use:
    pilot: str
    guidance: str
    model: str


def _safe(default=None):
    """A controller/storage outage must leave normal deliberation available."""
    def decorate(func):
        @wraps(func)
        def safe(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as error:
                log.warning("planning method unavailable in %s (%s)", func.__name__, type(error).__name__)
                return default
        return safe
    return decorate


class Methods:
    def __init__(self, mind):
        self.mind = mind

    def _read(self):
        return json.loads((self.mind.mind_state.get(KEY) or {}).get("text") or "{}")

    def _write(self, state):
        self.mind.mind_state.set(KEY, text=json.dumps(state, separators=(",", ":")), now=self.mind.clock())

    def _retire(self, state, reason):
        state.update(phase="retired", reason=reason, ended=self.mind.clock().isoformat())
        self._write(state)
        return state

    def _result(self, row):
        if row is None or row.verdict in research_review.NEGATIVE:
            return "lost_or_corrected"
        steps = self.mind.store.goal_steps(row.id) if row.kind == "goal" else [row]
        if any(step.verdict in research_review.NEGATIVE for step in steps):
            return "corrected_step"
        if row.status in MIND_ACTIVE_STATUSES:
            return "pending"
        if row.status != "done" or row.outcome != "done" or row.verified not in {"owner", "check"}:
            return "failed_or_unverified"
        # A completed goal alone is not evidence. Require checked findings with
        # distinct evidence fields even on hosts accepting a looser task check.
        if not steps:
            return "missing_steps"
        for step in steps:
            if not research_review.accepted(step):
                return "unverified_step"
            result = (step.result_metadata or {}).get("result")
            reviewed = research_review.read(step.result, result, context={research_review.EVIDENCE_VERSION: 1})
            if not reviewed.usable:
                return "missing_evidence"
        plan = (row.context or {}).get("plan") if row.kind == "goal" else None
        if research_plan.sequential(plan):
            if not goal_continuity.supported(self.mind.store, row):
                return "invalidated_sequence"
            # A goal can finish all planned steps with a provisional answer
            # when its budget left no slot for the independent check.
            if research_plan.conclusion(plan, steps) is None:
                return "unverified_sequence"
        return "checked"

    @_safe()
    def review(self):
        """Re-read even successful rows. An owner correction can arrive after adoption."""
        if not enabled():
            return
        state = self._read()
        if state.get("phase") not in {"canary", "active"}:
            return state
        if state.get("palette") != strategy.PALETTE or digest(strategy.render(state["keys"])) != state["method"]:
            return self._retire(state, "method_changed")
        now = self.mind.clock()
        if now >= datetime.fromisoformat(state["expires"]):
            return self._retire(state, "lease_expired")
        if state.get("reserved") and now >= datetime.fromisoformat(state["reserved"]) + timedelta(minutes=5):
            return self._retire(state, "interrupted")
        checked = 0
        failure = None
        for ident in state["rows"]:
            result = self._result(self.mind.store.get(ident))
            if result == "pending":
                break
            if result == "checked":
                checked += 1
            elif failure is None:
                failure = result
        if not failure and checked < state["checked"]:
            failure = "receipt_changed"
        if failure or checked >= MAX_USES:
            # The next proposal sees the count still supported at retirement.
            state["checked"] = checked
            return self._retire(state, failure or "lease_complete")
        if checked != state["checked"]:
            state.update(checked=checked, phase="active" if checked >= CANARY else "canary")
            self._write(state)
        return state

    @_safe()
    def status(self):
        # No user content, task ids, prompts, or synthetic method text.
        state = self._read()
        return {k: state[k] for k in ("phase", "method", "started", "expires", "checked", "ended", "reason")
                if k in state} | {"uses": len(state.get("rows", [])), "enabled": enabled()}

    def feedback(self):
        state = self.review() or {}
        if not state:
            return {}
        return {k: state[k] for k in ("phase", "keys", "checked", "reason") if k in state}

    def incumbent(self):
        state = self.review() or {}
        return state["keys"] if state.get("phase") in {"canary", "active"} else []

    @staticmethod
    def replaceable(state):
        return (state.get("phase") == "active" and not state.get("reserved")
                and len(state["rows"]) == state["checked"])

    @_safe()
    def consider(self, run, report):
        """Return the incumbent pilot only if a winning confirmation could not replace it yet."""
        if (not enabled() or self.mind.level != "trusted" or run["version"] != strategy.VERSION
                or not self.mind.enabled):
            return
        current = self.review()
        if current is None or current.get("pilot") == run["seed"]:
            return
        if current.get("phase") in {"active", "canary"}:
            if current["keys"] != run["incumbent"]:
                return
            # A regression on fresh tests also ends the current method. Require
            # a fresh comparison with baseline before authorizing a replacement.
            if current["model"] != run["model"]:
                self._retire(current, "binding_changed")
                return
            if METHOD_CRITICAL.intersection(report["reference"]["misses"]):
                self._retire(current, "retest_failed")
                return
            if not self.replaceable(current):
                if report["decision"] == "advance_in_trials" and run.get("recheck"):
                    return current["pilot"]
                return
        elif run["incumbent"]:
            return
        elif (current.get("phase") == "retired" and current["model"] == run["model"]
              and current["keys"] == run["selected"] and current["reason"] not in {"lease_complete", "lease_expired"}):
            return  # Repeating a method already rejected in the field is not a new experiment.
        if report["decision"] != "advance_in_trials" or not run.get("recheck"):
            return
        now = self.mind.clock()
        self._write({"phase": "canary", "pilot": run["seed"], "palette": strategy.PALETTE,
                     "keys": run["selected"], "method": report["challenger"]["method"], "model": run["model"],
                     "started": now.isoformat(), "expires": (now + LEASE).isoformat(), "checked": 0, "rows": []})

    @_safe()
    def reserve(self):
        if not enabled() or not self.mind.enabled or self.mind.level != "trusted":
            return
        state = self.review() or {}
        if (state.get("phase") not in {"canary", "active"} or state.get("reserved")
                or state["checked"] != len(state["rows"]) or len(state["rows"]) >= MAX_USES):
            return
        # Reserve before model I/O. A crash cannot turn a missing result into a pass.
        state["reserved"] = self.mind.clock().isoformat()
        self._write(state)
        return Use(state["pilot"], strategy.render(state["keys"]), state["model"])

    @_safe(False)
    def accept(self, use, response, proposal):
        state = self.review()
        if not state or not state.get("reserved") or state.get("pilot") != use.pilot or state["phase"] == "retired":
            return False
        if not enabled() or not self.mind.enabled or self.mind.level != "trusted":
            self._retire(state, "disabled")
        elif (response is None or not isinstance(proposal, dict)
              or not all(isinstance(proposal.get(key), str) and proposal[key].strip() for key in ("title", "body"))):
            self._retire(state, "invalid_response")
        elif strategy.signature(response) != use.model:
            self._retire(state, "binding_changed")
        else:
            return True
        return False

    @_safe()
    def bind(self, candidate, row):
        pilot = (candidate.extra or {}).get("planning_pilot")
        if not pilot:
            return
        state = self._read()
        if state.get("pilot") != pilot or not state.get("reserved") or state["phase"] == "retired":
            return
        if row is None or row.kind not in {"task", "goal"} or row.drive != "curiosity":
            self._retire(state, "unformed")
            return
        state.pop("reserved")
        state["rows"].append(row.id)
        self._write(state)
