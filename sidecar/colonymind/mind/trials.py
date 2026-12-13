"""Run one tool-free experiment request per spare tick, outside the tick lock."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta
import json
import logging
import secrets
import time

from colonymind.config import env_bool
from colonymind.usage import charged_tokens

from . import planning_methods, strategy, trial_score as score
from .strategy import signature as model_signature

log = logging.getLogger(__name__)
KEY = "capability_trials:v1"
HISTORY = 30
RESERVE = 900
IDLE = timedelta(minutes=5)
INTERVAL = timedelta(days=1)


def enabled():
    return env_bool("COLONYMIND_CAPABILITY_TRIALS")


def transfer_enabled():
    return planning_methods.enabled() and env_bool("COLONYMIND_TRIAL_TRANSFER")


async def evaluate(run, router, charge):
    """One model call. Account for failed attempts, reject route drift and never parse tools."""
    messages = score.request(run)
    run["calls"] += 1
    started = time.monotonic()
    try:
        reply = await asyncio.wait_for(router.complete(messages=messages, context=dict(score.ROUTE)), timeout=60)
    except Exception as exc:
        charge(charged_tokens(exc))
        raise
    elapsed = round((time.monotonic() - started) * 1000)
    tokens = charged_tokens(reply)
    charge(tokens)
    if not tokens or not getattr(reply, "model_id", None):
        raise ValueError("missing accounting or model")
    signature = model_signature(reply)
    if run.setdefault("model", signature) != signature:
        raise ValueError("route changed during trial")
    score.record(run, reply.content, tokens=tokens, elapsed_ms=elapsed)


class Trials:
    def __init__(self, mind):
        self.mind = mind
        self.job = None
        self.wake_at = None
        self.methods = planning_methods.Methods(mind)

    def _read(self):
        return json.loads((self.mind.mind_state.get(KEY) or {}).get("text") or "{}")

    def _write(self, data):
        self.mind.mind_state.set(KEY, text=json.dumps(data, separators=(",", ":")), now=self.mind.clock())

    def _confirm(self, run, data):
        history = data["history"]
        last = history[-1]
        if (score.confirm(run, last) or not run.get("incumbent") or not data.get("blocked_pilot")
                or len(history) < 2 or last.get("decision") != "advance_in_trials" or not last.get("recheck")):
            return
        # A repeated win can coincide with an outstanding field use. If the
        # same incumbent is now replaceable, remeasure once on fresh cases.
        # Only adjacent wins qualify. Neither report grants field authority.
        original = history[-2]
        if (last["recheck"] != original["seed"] or last["seed"] == run["seed"]
                or any(last.get(k) != original.get(k) for k in ("model", "selection", "palette", "suite"))
                or last["reference"]["method"] != original["reference"]["method"]
                or last["challenger"]["method"] != original["challenger"]["method"]):
            return
        field = self.methods._read()
        if (self.methods.replaceable(field) and field["pilot"] == data["blocked_pilot"]
                and field["model"] == last["model"]):
            score.confirm(run, original)

    def status(self):
        """Only aggregates enter status. The model's suggested methods stay in the experiment."""
        try:
            data = self._read()
            run = data.get("active") or {}
            planned = run or score.campaign("", self.mind.clock(), methods=planning_methods.enabled(),
                                            transfer=transfer_enabled())
            if not run and data.get("history") and not data.get("interruption") and planning_methods.enabled():
                keys = self.methods._read()
                incumbent = keys.get("keys", []) if keys.get("phase") in {"active", "canary"} else []
                planned = score.campaign("", self.mind.clock(), methods=True, incumbent=incumbent,
                                         transfer=transfer_enabled())
                self._confirm(planned, data)
            return {"calls": run.get("calls", 0), "expected": score.calls(planned), "next": data.get("next"),
                    "planning_method": self.methods.status(),
                    "last": (data.get("history") or [None])[-1], "interruption": data.get("interruption")}
        except (ValueError, TypeError, KeyError, AttributeError):
            return {"interruption": "invalid_state"}

    def cancel(self):
        if self.job is not None and not self.job.done():
            self.job.cancel()

    async def close(self):
        self.cancel()
        if self.job is not None:
            with suppress(asyncio.CancelledError):
                await self.job

    def _idle(self, now):
        m = self.mind
        if (not m.enabled or m.level != "trusted" or m.router is None or m.body_stale(now)
                or any(job is not None and not job.done() for job in (m.ideas.job, m._consolidation_task))):
            return False
        if m.store.intentions(kind=["task"], status=["approved", "dispatched"], limit=1):
            return False
        last = m._owner_last_turn()
        if last and now - last < IDLE:
            return False
        return (m.authority.tokens_allowed(now)
                and m.store.tokens_since(now - INTERVAL) + RESERVE <= m.policy.budgets.llm_tokens_per_day)

    def schedule(self, now, summary):
        self.methods.review()
        if not enabled() or (self.wake_at and now < self.wake_at):
            return
        if self.job is not None and not self.job.done():
            return
        if summary.get("formed") or summary.get("model_calls"):
            return
        self.job = asyncio.create_task(self._step())

    def _end(self, data, now, reason=None):
        run = data.pop("active")
        data["next"] = (datetime.fromisoformat(run["started"]) + INTERVAL).isoformat()
        self.wake_at = datetime.fromisoformat(data["next"])
        if reason:
            data["interruption"] = {"at": now.isoformat(), "reason": reason, "calls": run["calls"]}
        else:
            report = score.grade(run)
            report["model"] = run["model"]
            data["history"] = [*data.get("history", []), report][-HISTORY:]
            data["last_rows"] = run["rows"]
            data["last_methods"] = {arm: run[arm] for arm in score.ARMS}
            winner = "challenger" if report["decision"] == "advance_in_trials" else "reference"
            if run["version"] != strategy.VERSION:
                data["reference"] = run[winner]
            data["misses"] = score.feedback(run, report)
            data.pop("interruption", None)
        data.pop("blocked_pilot", None)
        self._write(data)
        if not reason:
            blocked = self.methods.consider(run, report)
            if blocked:
                data["blocked_pilot"] = blocked
                self._write(data)

    async def _step(self):
        """Persist a reservation first. An interrupted call invalidates this sample instead of being replayed."""
        now = self.mind.clock()
        try:
            data = self._read()
            run = data.get("active")
            if run and (run.get("pending") or not score.supported(run)
                        or (run.get("suite") and not transfer_enabled())
                        or now >= datetime.fromisoformat(run["expires"])):
                self._end(data, now, "interrupted_or_expired")
                return
            if not run and data.get("next"):
                self.wake_at = datetime.fromisoformat(data["next"])
                if now < self.wake_at:
                    return
            if not enabled() or not self._idle(now):
                return
            from . import inference_window
            if not await inference_window.available():
                return
            if not enabled() or not self._idle(self.mind.clock()):
                return
            if not run:
                feedback = dict(data.get("misses") or {})
                if feedback.get("suite") and not transfer_enabled():
                    feedback = {}
                if planning_methods.enabled():
                    feedback["field"] = self.methods.feedback()
                run = score.campaign(secrets.token_hex(16), now, data.get("reference", ""), feedback,
                                     methods=planning_methods.enabled(), incumbent=self.methods.incumbent(),
                                     transfer=transfer_enabled())
                if data.get("history") and not data.get("interruption"):
                    self._confirm(run, data)
                data["active"] = run
            if run["tokens"] + RESERVE > score.BUDGET or run["calls"] >= score.calls(run):
                self._end(data, now, "budget")
                return
            # Reserve conservatively in the ordinary ledger. Reconcile to measured cost on completion.
            row, created = self.mind.store.create_intention(
                kind="note", type="capability_trial", title="Synthetic capability measurement", drive="upkeep",
                cls="internal", decision="act", decision_reason="isolated evaluation", status="done",
                dedup_key=f"trial:{run['seed']}:{run['calls']}", hermes_kind="none", cost_tokens=RESERVE,
                created_at=now)
            if created != "created":
                self._end(data, now, "duplicate")
                return
            run["pending"] = True
            self._write(data)

            def charge(tokens):
                if tokens:
                    self.mind.store.update(row.id, cost_tokens=tokens)

            try:
                await evaluate(run, self.mind.router, charge)
            except asyncio.CancelledError:
                self._end(data, now, "cancelled")
                raise
            except Exception as error:
                self._end(data, now, type(error).__name__)
                return
            run.pop("pending")
            if (not self.mind.enabled or not enabled() or run["tokens"] > score.BUDGET
                    or (run.get("suite") and not transfer_enabled())):
                self._end(data, now, "disabled_or_budget")
            elif run["calls"] == score.calls(run):
                self._end(data, now)
            else:
                self._write(data)
        except Exception as error:
            # Experimental diagnostics cannot break ordinary task formation.
            self.wake_at = now + timedelta(hours=1)
            log.warning("capability trial suspended (%s)", type(error).__name__)
