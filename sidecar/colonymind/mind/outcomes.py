"""Outcomes: reconciliation, verification, expectations, feedback, the breaker and the autobiography.

Architecture 3.1 (outcome events), 3.3 (``success_check`` and ``verified``),
4.1 (autobiography) and 4.6 (implicit feedback). The body reports the state of
every ``mind:*`` task from its run row; that report is the source of truth
for ``outcome``. ``verified`` records which verifier ran: the owner, a
deterministic check over mind-observable state, or a Hermes failure. Only a
check that actually ran counts, and only the mind grants ``owner`` or
``check``: the body may report a Hermes failure (``BODY_VERIFIERS``), and only
with a reason; a blocked task with a reason is a Hermes failure too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from colonymind.initiatives.models import StoredInitiative
from colonymind.util.temporal import now_utc

from . import goal_continuity, objective_evidence, project_execution, research_plan, research_replication, research_review
from .answers import EXPLICIT, PATHS as ANSWER_PATHS
from .rank import CHECK_IN_TYPES, OUTREACH_ANSWER, OUTREACH_TOPIC, OUTREACH_TYPES

logger = logging.getLogger(__name__)

# The body's task states -> the intention outcome. ``None`` is progress only.
STATUS_TO_OUTCOME: Dict[str, Optional[str]] = {
    "done": "done", "completed": "done", "complete": "done", "success": "done",
    "failed": "failed", "error": "failed", "failure": "failed",
    "blocked": "blocked",
    "archived": "cancelled", "cancelled": "cancelled", "canceled": "cancelled",
    "expired": "expired", "timeout": "expired", "denied": "denied",
    "running": None, "in_progress": None, "claimed": None, "todo": None, "ready": None,
    "triage": None, "dispatched": None, "uncertain": "uncertain",
}
TERMINAL_OUTCOMES = frozenset({"done", "failed", "expired", "denied", "cancelled", "uncertain"})
# The verdict a settlement implies. An ask's comes only from the owner's own answer (``owner_answer``): its lapse
# and any other answer imply none.
IMPLICIT_VERDICT = {"cancelled": "dismissed", "expired": "ignored", "denied": "dismissed"}
# How an answer reached an ask when the owner's own message gave it: a reaction, a quoted reply, their next message
# or a list (``answers.PATHS``, recorded by ``Mind.read_answer``), or the owner's explicit answer naming the ask on an
# owner channel whose platform the credential is granted the owner on (``answers.EXPLICIT``, recorded by
# ``Mind.answer_explicit``). Any other path (``console``: the CLI, a credential, a script) is someone else's answer.
OWNER_ANSWER_PATHS = frozenset((*ANSWER_PATHS, EXPLICIT))
# ``by`` of an answer given anywhere but the owner's own turn, whatever path it names. A ``by`` can only narrow:
# it is a label the caller may choose (the console routes take it from the request), so no ``by`` makes an answer
# the owner's.
OPERATORS = frozenset({"cli", "api", "operator", "console"})
VERDICTS = ("actioned", "dismissed", "ignored", "useful", "not_useful", "wrong")
# What replaces a withdrawn verdict's feedback: a neutral contribution (the feedback store's multiplier for it is 1),
# so the type's multiplier is replayed as if the verdict had never counted.
WITHDRAWN = "withdrawn"
# Task types whose completion summary is a finding the agent keeps (architecture 4.5): research and
# investigations write what they learned as an autobiography entry a later turn recalls. A follow-up the
# owner asked for in reply to an outreach is research too (architecture 4.10).
FINDING_TYPES = frozenset({"research", "question", "mastery_investigation", "goal_step", "outreach_followup"})
FINDING_CHARS = 800
# What a task the body reported came to is kept as an entry of its own, attributed to that task (``result``): the
# report as the body sent it, for a later turn to recall.
RESULT_CHARS = 4000
# The label of work reported done whose success check did not pass: it settles as failed under this label.
CHECK_NOT_PASSED = "check_not_passed"
# The label of a failed task whose run was stopped at its runtime limit.
ELAPSED = "elapsed"
OWNER_EVIDENCE = ("appraisal:", "turn:", "claim:")   # evidence read from what the owner said
VERIFIERS = frozenset({"owner", "check", "hermes_failure", "none"})
# What a body report may claim (architecture 4.8): a Hermes failure with a reason. ``owner`` and
# ``check`` are the mind's to grant; a claimed one is ignored and the verifier computed.
BODY_VERIFIERS = frozenset({"hermes_failure"})
# What the mind hands the body: an approved task (``Mind.dispatch``), then bound to a Hermes object, and an
# approved message (the outbox), then sending. A note, a goal, or a row still deferred or asked never is.
BODY_KINDS, BODY_STATUSES = frozenset({"task", "message"}), frozenset({"approved", "dispatched", "sending"})


def owner_answer(by: Any, details: Mapping[str, Any] | None = None) -> Optional[bool]:
    """Whether a settlement is the owner's own answer, given in their own turn: True; False for an answer anyone
    else gave (an operator at the console, the CLI or a credential, whatever ``by`` it names); None when the
    settlement is no answer (a lapse, the mind's own withdrawal, a body report).

    Read from the path the answering code recorded after its own checks (``details['answer']['path']``:
    ``Mind.read_answer`` records a reaction, a reply, a follow-up or a list only for a message that passed the
    owner gate; ``Mind.answer``, the console's no, records ``console``), never from words and never from ``by``
    alone: ``by`` is the caller's label, so it can take the owner's attribution away (an operator's ``by`` is never
    the owner's) but never give it. A console answer is therefore someone else's whatever ``by`` it names,
    ``owner-turn:`` included, and so is a path no release records any more. A settlement that recorded no answer
    path is no answer, unless an operator's ``by`` names who gave it."""
    who = str(by or "").strip()
    if who in OPERATORS:
        return False
    answer = (details or {}).get("answer") if isinstance(details, Mapping) else None
    if isinstance(answer, Mapping):
        return str(answer.get("path") or "") in OWNER_ANSWER_PATHS
    return None


def handed_to_body(row: Any) -> bool:
    """Whether the body was ever handed this row, and so may report its outcome."""
    return getattr(row, "kind", None) in BODY_KINDS and getattr(row, "status", None) in BODY_STATUSES


def _reason(summary: Any, error: Any) -> str:
    return str(error or summary or "").strip()


# Stock kanban's words for a run it killed at ``max_runtime_seconds`` (kanban_db_dispatch.enforce_max_runtime).
_RUNTIME_LIMIT = re.compile(r"^elapsed \d+s > limit \d+s$")


def timed_out(run: Any, error: Any = None) -> bool:
    """True when the reported run was stopped at its runtime limit."""
    if isinstance(run, dict) and "timed_out" in {str(run.get("outcome") or ""), str(run.get("status") or "")}:
        return True
    return bool(_RUNTIME_LIMIT.match(str(error or "").strip()))


def hermes_reason(row: StoredInitiative) -> str:
    """The reason Hermes gave for a failed or blocked task it reported, or ``""`` when the row is not
    a Hermes failure with a reason (what the nightly lesson packet quotes)."""
    if row is None or row.verified != "hermes_failure" or row.outcome not in {"failed", "blocked"}:
        return ""
    return str(row.failed_reason or row.result or "").strip()


class Autobiography:
    """Owner-audience ledger entries with ``origin='mind'`` (architecture 4.1).

    ``scope='person'`` under the owner contact, role ``assistant``, no claim
    extraction: ordinary recall finds them in any later session, and nothing
    the mind did is ever read as something the owner said.
    """

    SESSION = "mind"
    # Intentions built from what people said (a contradiction question quotes two statements): the record
    # names them without those words.
    QUOTING_TYPES = frozenset({"contradiction"})

    def __init__(self, ledger: Any, *, owner_id: str | None, clock=None) -> None:
        self.ledger = ledger
        self.owner_id = owner_id
        self.clock = clock or (lambda: now_utc())

    @classmethod
    def name(cls, row: StoredInitiative) -> str:
        """How the record names an intention: its title, except for one that quotes people's statements.
        Erasure follows source lineage only inside one contact's sources, so an owner-side entry that
        repeated another person's words would outlive that person's erasure."""
        if row.type in cls.QUOTING_TYPES:
            return "a question about two recorded statements that disagree"
        return row.description

    def record(self, intention_id: str, event: str, text: str, *, contact_id: str | None = None,
               lineage: Sequence[str] = (), scope: str = "person", staged: Any = None, **metadata: Any) -> bool:
        """One entry under the owner, or under ``contact_id`` (an episode summary lands with its own
        contact, so that person's later sessions recall it); never a claim. ``lineage``: the audience's
        own source turns the text was made from, recorded as the entry's supplied sources, so erasing any
        of them erases the entry too (the ledger's erasure closure). ``scope='session'`` keeps an entry
        out of every other session's recall (a lesson is the mind's working record, not a memory). ``staged``: the
        secrets a caller sealed in ``text`` and ``metadata`` itself (``colonymind.secrets.seal.Staged``), stored in
        the sealed store once the entry is admitted, as the ledger stores its own."""
        audience = contact_id or self.owner_id
        if self.ledger is None or not audience or not text.strip():
            return False
        now = self.clock()
        message = {"role": "assistant", "content": text.strip(),
                   "metadata": {"origin": "mind", "intention_id": intention_id, "event": event, **metadata}}
        if metadata.get('source_message_hashes'):
            message['_source_message_hashes'] = metadata['source_message_hashes']
        try:
            if lineage:
                message["_supplied_sources"] = self.ledger.source_references(
                    list(lineage), contact_id=audience, session_id=self.SESSION)
            extra = {"staged": staged} if staged is not None else {}
            return bool(self.ledger.record_source(
                f"mind:{intention_id}:{event}", contact_id=audience, session_id=self.SESSION,
                messages=[message], scope=scope, occurred_at=now.isoformat(), derive_claims=False, **extra))
        except Exception as error:
            logger.warning("autobiography entry not written (%s)", type(error).__name__)
            return False


def evaluate_check(check: Any, *, commitments: Any = None, followups: Any = None,
                   summary: str = "", result: Any = None, steps_done: int | None = None,
                   now: datetime | None = None, subject: StoredInitiative | None = None) -> Optional[bool]:
    """A deterministic check over state the mind can observe without tools.

    Returns True or False when the check ran, None when it cannot run (an
    unknown kind or a store that is not wired), so ``verified`` stays honest.
    ``steps_done`` is the number of finished steps of an agent-owned goal,
    for the ``steps_done`` check kind.
    """
    if isinstance(check, str):
        try:
            check = json.loads(check)
        except (ValueError, RecursionError):
            return None
    if not isinstance(check, dict):
        return None
    kind = str(check.get("kind") or "")
    if kind in objective_evidence.EXTERNAL and objective_evidence.enabled():
        return objective_evidence.external(check, commitments, followups, now or now_utc(), subject)
    if kind == "commitment_resolved":
        if commitments is None or not check.get("commitment_id"):
            return None
        row = commitments.get(str(check["commitment_id"]))
        if row is None:
            return None
        # Only a resolution from outside the intention (the owner, the conversation) verifies it:
        # the worker cannot close the row itself, and the body's report closes it after this check
        # runs, so an open row says nothing about whether the work was done.
        return True if row.get("status") == "fulfilled" else None
    if kind == "reply_recorded":
        if followups is None or not check.get("wait_id"):
            return None
        try:
            row = followups.get(str(check["wait_id"]))
        except ValueError:
            return None
        return bool(row.get("reply"))
    if kind == "result_field":
        field = str(check.get("field") or "")
        if not field:
            return None
        if objective_evidence.enabled():
            return objective_evidence.populated(field, summary, result)
        if isinstance(result, dict) and field in result:
            return bool(result[field])
        text = summary or ""
        return bool(re.search(rf"(?im)(^|[\s\"'*_]){re.escape(field)}\s*[:=]", text)) or f'"{field}"' in text
    if kind == "steps_done":
        if steps_done is None:
            return None
        if objective_evidence.enabled():
            count = check.get("count", 1)
            return type(count) is int and 0 < count <= steps_done
        try:
            return int(steps_done) >= int(check.get("count") or 1)
        except (TypeError, ValueError):
            return None
    return None


_REPORT_LINE_LEAD = "Start your completion summary with a line of this form:"


def _tells_the_form(field: str, body: str) -> bool:
    """Whether a task body already tells its worker how to report ``field``: the instruction below, the placeholder
    form (``finding: <...>``) or the field as a quoted key (``{"lesson_ops": [...]}``). A quoted earlier result
    (``finding: the first step's answer``) is evidence, not an instruction."""
    return (_REPORT_LINE_LEAD in body or f'"{field}"' in body
            or bool(re.search(rf"(?im)(^|[\s\"'*_]){re.escape(field)}\s*[:=]\s*<", body)))


def report_line(check: Any, body: str) -> str:
    """What closes the body of a task whose done-check reads its report (``result_field``): the line the report must
    carry for the task to count as done. ``""`` for any other check, and for a body that tells the form itself. A body
    that only quotes the field (an earlier step's labelled result, a quoted message) is still told the line."""
    if evaluate_check(check, summary="") is not False:
        return ""
    field = str((json.loads(check) if isinstance(check, str) else check)["field"])
    if _tells_the_form(field, body):
        return ""
    return (f"\n\n{_REPORT_LINE_LEAD}\n{field}: <what you found or made>\n"
            "The task counts as done only with that line. If you could not get there, leave the line out and report "
            "what is missing.")


def invalidation_reason(condition: Any, *, commitments: Any = None, followups: Any = None) -> Optional[str]:
    """Why an intention's ``invalidates_if`` condition holds now, or None while it does not.

    ``commitment:<id>:resolved`` holds once the commitment is fulfilled or
    cancelled; ``reply_wait:<id>:reply`` once the awaited reply is recorded.
    An unknown condition, or a store that is not wired, never invalidates.
    """
    if not isinstance(condition, str) or condition.count(":") < 2:
        return None
    kind, _, rest = condition.partition(":")
    ident, _, event = rest.rpartition(":")
    if not ident:
        return None
    if kind == "commitment" and event == "resolved" and commitments is not None:
        row = commitments.get(ident)
        status = row.get("status") if isinstance(row, dict) else None
        return f"commitment {ident} is {status}" if status in {"fulfilled", "cancelled"} else None
    if kind == "reply_wait" and event == "reply" and followups is not None:
        try:
            row = followups.get(ident)
        except ValueError:
            return None
        return f"reply wait {ident} has its reply" if isinstance(row, dict) and row.get("reply") else None
    return None


class Outcomes:
    def __init__(self, store: Any, *, authority: Any = None, feedback: Any = None, expectations: Any = None,
                 commitments: Any = None, followups: Any = None, autobiography: Autobiography | None = None,
                 clock=None) -> None:
        self.store = store
        self.authority = authority
        self.feedback = feedback
        self.expectations = expectations
        self.commitments = commitments
        self.followups = followups
        self.autobiography = autobiography
        self.clock = clock or (lambda: now_utc())
        self.on_breaker_trip = None  # callable(cls, state) set by the tick
        self.on_settled = None       # callable(row, outcome, check_result) set by the tick: concerns and satiation
        self.on_blocked = None       # callable(row) set by the tick: a blocked task's report to whom it is owed
        self._recheck_after = ""
        self.upgrade()

    # -- the release's one-time steps --------------------------------------------------------

    def upgrade(self) -> Dict[str, List[str]]:
        """The one-time steps for asks from before answers were read from the owner's own turn (``migrations``),
        run when the mind opens its store: the verdicts an operator's answer left are cleared, their feedback
        withdrawn first (``withdraw``; an ask whose feedback cannot be withdrawn keeps its verdict for the next
        start), and an open ask's last notice of the earlier format is recorded as a list binding, so a quoted reply
        to it still binds. Each step changes nothing when run again; one that fails is tried again at the next
        start."""
        done: Dict[str, List[str]] = {}
        if not callable(getattr(self.store, "get_history", None)):
            return done
        from colonymind import migrations
        steps = (("cleared", lambda: migrations.clear_operator_verdicts(self.store, withdraw=self.withdraw,
                                                                        now=self.clock())),
                 ("bound", lambda: migrations.bind_earlier_notices(self.store, now=self.clock())))
        for name, step in steps:
            try:
                done[name] = step()
            except Exception as error:
                logger.warning("upgrade step %s not run (%s); tried again at the next start", name,
                               type(error).__name__)
        return done

    def withdraw(self, row: StoredInitiative) -> None:
        """Take a verdict's feedback back: every key it fed (``_feedback_keys``, and the type's own key an approval
        fed) gets the neutral ``withdrawn`` in its place, so each multiplier is replayed as if it never counted.

        Raises when that cannot be done: the feedback store did not open at this start, or refused a key. The
        caller keeps the verdict for a later try; keys already withdrawn stay so (withdrawing again changes
        nothing)."""
        if self.feedback is None:
            raise RuntimeError("no feedback store to withdraw the verdict's feedback from")
        for key in dict.fromkeys([f"{row.type}:{row.drive}", *self._feedback_keys(row)]):
            self.feedback.record(key, WITHDRAWN, source=row.id)

    # -- reconciliation -------------------------------------------------------------

    def record(self, intention_id: str, *, status: str, outcome: str | None = None, final: bool | None = None,
               hermes_ref: str | None = None, summary: str = "", error: str | None = None,
               verified: str | None = None, result: Any = None, run: Any = None,
               by: str = "body", implicit_verdict: bool = True, block_kind: str | None = None,
               details: Mapping[str, Any] | None = None, guard: Any = None) -> Optional[StoredInitiative]:
        """Apply one body report. Idempotent: a terminal row is left as it is. ``details`` join the settling
        history row (the owner's answer that settled an ask: its path and reader, ``Mind.read_answer``).
        ``guard`` (``initiatives.store.SettleGuard``): the settling transition happens only while the row is still
        in the status it names, in one SQLite transaction with the guard's writes (``TransitionRefused`` otherwise,
        nothing written).

        ``status`` is the Hermes (kanban) status. When the body also names the
        ``outcome`` it read from the task and its run row, that reading is
        used; ``final: False`` (a failed run that Hermes requeued) is progress
        and is logged without settling the intention. ``implicit_verdict``
        False keeps a cancellation the world caused (an obligation that
        resolved itself) from counting as the owner's dismissal of the type.
        An ask's settlement implies a verdict only when it is the owner's own
        answer (``owner_answer``): an operator's answer, a lapse and the
        mind's withdrawal record the outcome and no verdict.
        """
        row = self.store.get(intention_id)
        if row is None or not row.kind:
            return None
        if guard is not None and row.status not in guard.expect:
            from colonymind.initiatives.store import TransitionRefused
            raise TransitionRefused(row.id, row)
        status_key = str(status or "").strip().lower()
        outcome_key = str(outcome or "").strip().lower()
        if outcome_key:
            resolved = STATUS_TO_OUTCOME.get(outcome_key, outcome_key if outcome_key in TERMINAL_OUTCOMES else "uncertain")
        else:
            resolved = STATUS_TO_OUTCOME.get(status_key, "uncertain" if status_key else None)
        updates: Dict[str, Any] = {}
        if hermes_ref and hermes_ref != row.hermes_ref:
            updates["hermes_ref"] = hermes_ref
            updates["hermes_kind"] = row.hermes_kind if row.hermes_kind not in {None, "none"} else \
                ("message" if row.kind == "message" else "kanban")
        if (objective_evidence.enabled() and by == "body" and row.kind == "task"
                and row.hermes_ref and updates and not (row.context or {}).get(research_replication.ROLE)):
            # A final report or replay cannot substitute a different task's receipt.
            return row
        if row.hermes_ref and project_execution.protected(row):
            if updates and by == "body" and row.outcome not in TERMINAL_OUTCOMES:
                logger.warning("ignored mismatched project receipt for %s", row.id)
                return row
            updates.clear()
        if row.outcome in TERMINAL_OUTCOMES:
            # Once an independent check has used a worker receipt, a replay cannot replace it.
            if updates and not (row.context or {}).get(research_replication.ROLE):
                self.store.update(intention_id, **updates)
            return self.store.get(intention_id)
        if by == "body" and not handed_to_body(row):
            # The body reports on the work the mind handed it (``dispatch``: approved tasks) and on nothing
            # else: an owner question, a deferred or asked row, a note or a goal is never its to settle.
            logger.warning("body report for %s ignored: a %s %s row was never handed to the body",
                           row.id, row.status, row.kind)
            return row
        if final is False and resolved in TERMINAL_OUTCOMES:
            # ``summary`` on its own: whether a retry made progress is read against it (``_breaker_count``).
            return self.store.transition(intention_id, row.status, action=f"run_{resolved}", at=self.clock(),
                                         details={"by": by, "status": status_key, "error": (error or summary or "")[:500],
                                                  "summary": str(summary or "")[:500],
                                                  "run": run if isinstance(run, dict) else None}, **updates)
        if resolved is None:
            if row.status == "approved" and hermes_ref:
                return self.store.transition(intention_id, "dispatched", action="bound", at=self.clock(), **updates)
            if updates:
                self.store.update(intention_id, **updates)
            return self.store.get(intention_id)
        if resolved == "blocked":
            # A block Hermes gives a reason for is a Hermes failure (a pitfall may be learned from it); the
            # row stays open, and a later report settles it and recomputes the verifier.
            reason = _reason(summary, error)
            if reason:
                updates.update(verified="hermes_failure", failed_reason=reason[:2000])
            if row.type == project_execution.TYPE:
                # Advisory only. A subsequent report replaces the hint, even when untyped.
                metadata = dict(row.result_metadata or {})
                previous = metadata.get(project_execution.TYPE, {})
                if isinstance(previous, dict) and "input_request" in previous:
                    metadata.pop(project_execution.TYPE)
                    updates["result_metadata"] = metadata
                if (by == "body" and status == outcome == "blocked" and final is True
                        and block_kind == "needs_input" and not error and not verified and result is None
                        and isinstance(run, dict) and run.get("status") == run.get("outcome") == "blocked"
                        and type(run.get("id")) is int and run["id"] > 0
                        and isinstance(run.get("ended_at"), str) and run["ended_at"].strip()
                        and row.status == "dispatched" and row.hermes_kind == "kanban"
                        and row.hermes_ref and row.hermes_ref == hermes_ref
                        and isinstance(summary, str) and summary.strip() and len(summary) <= 4000):
                    metadata[project_execution.TYPE] = project_execution.input_marker(row, summary)
                    updates["result_metadata"] = metadata
            updated = self.store.update(intention_id, outcome="blocked", result=summary or error or row.result,
                                        **updates)
            if callable(self.on_blocked) and updated is not None:
                try:
                    self.on_blocked(updated)
                except Exception as error:
                    logger.warning("blocked hook failed for %s (%s)", updated.id, type(error).__name__)
            return updated
        return self._settle(row, resolved, summary=summary, error=error, verified=verified, result=result, run=run,
                            by=by, updates=updates, implicit_verdict=implicit_verdict, details=details, guard=guard)

    def _settle(self, row: StoredInitiative, outcome: str, *, summary: str, verified: str | None,
                result: Any, by: str, updates: Dict[str, Any], error: str | None = None,
                run: Any = None, implicit_verdict: bool = True,
                details: Mapping[str, Any] | None = None, guard: Any = None) -> Optional[StoredInitiative]:
        now = self.clock()
        check_result = evaluate_check(row.success_check, commitments=self.commitments, followups=self.followups,
                                      summary=summary, result=result, now=now, subject=row) if row.success_check else None
        context = row.context if isinstance(row.context, dict) else {}
        review = None
        worker_summary = summary
        project_check = None
        if row.type == project_execution.TYPE:
            project_check = {"assessment": "incomplete"}
            if outcome == "done":
                project_check = project_execution.review(getattr(self.store, "_ideas", None), row, summary,
                                                        updates.get("hermes_ref", row.hermes_ref), now)
                summary, result = f"Private project deliverable: {project_check['assessment']}", None
            check_result = project_check["assessment"] == "supported"
        elif row.parent_goal_id and context.get("plan_kind") == research_plan.KIND:
            parsed = research_review.read(summary, result, context=context)
            assessment = "incomplete"
            if outcome == "done":
                previous = [step for step in self.store.goal_steps(row.parent_goal_id) if step.id != row.id]
                receipt = updates.get("hermes_ref", row.hermes_ref)
                if (objective_evidence.enabled() and context.get(research_replication.ROLE)
                        and row.hermes_ref and receipt != row.hermes_ref):
                    # Let the existing replica review reject the swapped reference, preserving the genuine one.
                    updates.pop("hermes_ref", None)
                    updates.pop("hermes_kind", None)
                # A previously dispatched check can return after a correction to a predecessor.
                if research_plan.replica(context) and not goal_continuity.supported(
                        self.store, self.store.get(row.parent_goal_id)):
                    assessment = "prerequisite_lost"
                else:
                    assessment = research_review.assessment(row, parsed, previous, receipt)
            review = {"assessment": assessment, "gap": bool(parsed.gap)}
            check_result = assessment in {"source_supplied", "report_only", research_replication.CORROBORATED}
            if check_result and context.get(research_replication.ROLE) == research_replication.PRIMARY:
                # Outreach reads the text. Show only the fields that the check actually compared.
                summary = (f"finding: {parsed.finding}\nevidence: {parsed.evidence}\n"
                           f"gap: {parsed.gap or 'none'}")
        elif (row.kind == "goal" and by == "mind" and outcome in {"done", "expired"}
              and research_plan.sequential(context.get("plan"))):
            review = research_review.checkpoint(context["plan"], self.store.goal_steps(row.id))
            summary = f"{summary}. {research_review.review_line(review)}"
        # The success check decides (docs/MIND.md, Verification). The owner's word stands whatever the check
        # says, and a check the mind ran itself (a goal closed over its finished steps) is the check that passed.
        # Any other report of done whose check did not pass settles as failed under ``CHECK_NOT_PASSED``.
        vouched = by != "body" and verified in {"owner", "check"}
        if vouched and verified == "check" and outcome == "done" and row.success_check:
            check_result = True
        assessment = None
        if objective_evidence.enabled() and outcome == "done" and row.kind in {"task", "goal"}:
            assessment = objective_evidence.assess(row, check_result, now, owner=vouched and verified == "owner")
        unmet = outcome == "done" and check_result is False and not vouched
        if unmet:
            outcome = "failed"
        reason = _reason(summary, error)
        # The mind's own callers name their verifier (an owner switch, a goal it closed); a body report
        # may claim only a Hermes failure, which it is only with a reason.
        claimed = verified in VERIFIERS and (by != "body" or (
            verified in BODY_VERIFIERS and outcome == "failed" and bool(reason)))
        if unmet:
            verifier = "check"
        elif claimed:
            verifier = verified
        elif outcome == "failed" and reason:
            verifier = "hermes_failure"
        elif check_result is not None:
            verifier = "check"
        else:
            verifier = "none"
        status = {"done": "done", "failed": "failed", "expired": "expired", "denied": "cancelled",
                  "cancelled": "cancelled", "uncertain": "uncertain"}[outcome]
        metadata = dict(row.result_metadata or {})
        if assessment:
            metadata["objective"] = assessment
        if project_check:
            metadata[project_execution.TYPE] = project_check
        if review is not None:
            metadata["research_review"] = review
            if (context.get(research_replication.ROLE) == research_replication.PRIMARY
                    and worker_summary and worker_summary != summary):
                metadata["worker_summary"] = worker_summary
        if result is not None:
            metadata["result"] = result   # the structured report; a parent goal's check reads it too
        if check_result is not None:
            metadata["check"] = {"passed": check_result, "at": now.isoformat()}
        if isinstance(run, dict):
            metadata["run"] = run
        if error:
            metadata["error"] = str(error)[:500]
        counted = True
        label = {}
        if unmet:
            # The work ran and reported; what it reported is kept as the evidence the check read. Not a wrong act.
            counted, label = False, {"label": CHECK_NOT_PASSED}
            metadata["breaker"] = {"counted": False, "reason": "check not passed"}
            reason = f"check failed: {reason or 'done'}"[:2000]
        elif outcome == "failed":
            counted, why = self._breaker_count(row, run=run, error=error, summary=summary, result=result)
            metadata["breaker"] = {"counted": counted, **({"reason": why} if why else {})}
            label = {"label": ELAPSED} if timed_out(run, error) else {}
        stamps = {"done": {"completed_at": now},
                  "failed": {"failed_at": now, "failed_reason": reason or outcome},
                  "expired": {"cancelled_at": now, "cancelled_reason": "expired"},
                  "denied": {"cancelled_at": now, "cancelled_by": by, "cancelled_reason": "denied"},
                  "cancelled": {"cancelled_at": now, "cancelled_by": by, "cancelled_reason": summary or "cancelled"},
                  "uncertain": {}}[outcome]
        # A cancellation while the mind is off is the switch, and one the world caused (the
        # obligation resolved itself) is not the owner's verdict on the type either.
        enabled = getattr(self.authority, "enabled", True) if self.authority is not None else True
        # An expired ask for a check-in is the owner's silence, not the contact's: it teaches nothing.
        implicit_verdict = implicit_verdict and not (outcome == "expired" and row.drive == "social")
        # Only the owner's own answer teaches (docs/MIND.md, Asks): an answer anyone else gave records the outcome
        # and no verdict, and an ask settled any other way (its lapse, the mind's withdrawal) is none either.
        answered = owner_answer(by, details)
        if answered is False or (row.status == "asked" and answered is not True):
            implicit_verdict = False
        verdict = row.verdict or (IMPLICIT_VERDICT.get(outcome) if enabled and implicit_verdict else None)
        settle_guard = {"guard": guard} if guard is not None else {}
        updated = self.store.transition(
            row.id, status, action=f"outcome_{outcome}", at=now,
            details={**dict(details or {}), "by": by, "verified": verifier, "check": check_result, **label},
            outcome=outcome, verified=verifier, result=summary or error or row.result, result_metadata=metadata,
            verdict=verdict, **settle_guard, **stamps, **updates)
        self._resolve_expectation(updated, outcome, check_result)
        if verdict and not row.verdict:
            self._feedback(updated, verdict)
        if outcome == "failed" and counted and self.authority is not None and updated is not None:
            self._breaker(updated)
        lineage = self._lineage(updated) if updated is not None else None
        # ``lineage`` None: the sources this work was made from are no longer current, so nothing made from them
        # is written into memory.
        if self.autobiography is not None and updated is not None and lineage is not None:
            self.autobiography.record(updated.id, f"outcome_{outcome}", self._narrate(updated, check_result),
                                      outcome=outcome, verified=verifier, lineage=lineage)
            if review and review.get("replication") == research_replication.CORROBORATED and outcome == "done":
                # Keep a pointer rather than indexing the claim forever. A later correction may invalidate it.
                primary, check = review["accepted"][-2:]
                topic = self._topic(updated)
                self.autobiography.record(updated.id, "finding",
                                          f"At closure two reports agreed on {topic}. Check current findings "
                                          f"{primary} and {check} for corrections before relying on them.",
                                          topic=topic, verified=verifier, audience="owner")
            elif updated.type in FINDING_TYPES and review is not None:
                # Persist structured-only findings too. The source is the worker, not an independent judge.
                entry = research_review.accepted(updated)
                if entry and not context.get(research_replication.ROLE):
                    self.autobiography.record(updated.id, "finding", entry.memory(self._topic(updated)),
                                              topic=self._topic(updated), verified=verifier, audience="owner")
            elif outcome == "done" and updated.type in FINDING_TYPES and str(summary or "").strip():
                self.autobiography.record(updated.id, "finding", self._finding(updated, summary),
                                          topic=self._topic(updated), verified=verifier,
                                          audience=self.finding_audience(updated))
            elif by == "body" and updated.kind == "task" and str(summary or "").strip():
                self.autobiography.record(updated.id, "result", self._result(updated, summary),
                                          outcome=outcome, verified=verifier, lineage=lineage)
        if callable(self.on_settled) and updated is not None:
            try:
                self.on_settled(updated, outcome, check_result)
            except Exception as error:
                logger.warning("settle hook failed for %s (%s)", updated.id, type(error).__name__)
        return updated

    async def recheck(self, now: datetime) -> int:
        """Attach late evidence to the same report, without replaying settlement or delivery."""
        if not objective_evidence.enabled():
            return 0
        rows, self._recheck_after = objective_evidence.waiting(self.store, self._recheck_after)
        changed = 0
        for row in rows:
            check = objective_evidence.spec(row.success_check)
            basis = str(check.get("kind") or "")
            if (not objective_evidence.pending(row) or basis not in objective_evidence.EXTERNAL
                    or basis != row.result_metadata["objective"].get("basis")):
                continue
            try:
                passed = await asyncio.to_thread(objective_evidence.external, check, self.commitments,
                                                 self.followups, now, row)
            except Exception as exc:
                logger.warning("verification deferred for %s (%s)", row.id, type(exc).__name__)
                continue
            if passed is None or self.store.get(row.id) != row:
                continue  # The source is still open or the owner rated the task during the read.
            proof = objective_evidence.assess(row, passed, now, owner=False)
            metadata = {**row.result_metadata, "objective": proof, "check": {"passed": passed, "at": now.isoformat()}}
            updated = self.store.transition(row.id, row.status, action="objective_" + proof["assessment"],
                                            at=now, verified="check", result_metadata=metadata, details=proof)
            self._resolve_expectation(updated, "done", passed)
            changed += 1
        return changed

    # -- owner verdicts ---------------------------------------------------------------

    def rate(self, intention_id: str, verdict: str, *, by: str = "owner") -> Optional[StoredInitiative]:
        """An explicit verdict: recorded, fed back to the ranker, and ``verified='owner'``
        when it says whether the outcome was right."""
        verdict = str(verdict or "").strip().lower()
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
        row = self.store.get(intention_id)
        if row is None or not row.kind:
            return None
        updates: Dict[str, Any] = {"verdict": verdict}
        if (verdict in {"useful", "not_useful", "wrong"} and row.outcome in TERMINAL_OUTCOMES
                and (by == "owner" or not objective_evidence.enabled())):
            updates["verified"] = "owner"
            if by == "owner" and "objective" in (row.result_metadata or {}):
                proof = objective_evidence.assess(row, None, self.clock(), owner=True)
                if verdict != "useful":
                    proof["assessment"] = "contradicted"
                updates["result_metadata"] = {**row.result_metadata, "objective": proof}
        updated = self.store.transition(row.id, row.status, action="rated", details={"verdict": verdict, "by": by},
                                        at=self.clock(), **updates)
        self._feedback(updated, verdict)
        if self.autobiography is not None and updated is not None:
            name = Autobiography.name(updated)
            text = (f"The owner rated '{name}' as {verdict}." if by == "owner"
                    else f"'{name}' was scored {verdict} ({by}).")
            self.autobiography.record(updated.id, "rated", text, verdict=verdict, by=by)
        return updated

    # -- helpers -------------------------------------------------------------------------

    def _feedback(self, row: Optional[StoredInitiative], verdict: str) -> None:
        """One contribution per intention and key: a later verdict on the same intention replaces
        the earlier one (an owner rating after an implicit verdict), it never adds to it."""
        if row is None or self.feedback is None:
            return
        outcome = {"useful": "actioned", "not_useful": "dismissed", "wrong": "dismissed"}.get(verdict, verdict)
        for key in self._feedback_keys(row):
            try:
                self.feedback.record(key, outcome, source=row.id)
            except Exception as error:
                logger.warning("feedback not recorded for %s (%s)", key, type(error).__name__)

    @staticmethod
    def _feedback_keys(row: StoredInitiative) -> List[str]:
        """The feedback keys a verdict on ``row`` feeds."""
        context = row.context if isinstance(row.context, dict) else {}
        if row.type in OUTREACH_TYPES or row.type == OUTREACH_ANSWER:
            # Outreach teaches which kinds of message and which topics the owner values: its type and its
            # topic, never ``reach_out:<owner>``, which weighs every discretionary owner notice.
            keys = [f"{row.type}:{row.drive}"]
            if context.get("topic_slug"):
                keys.append(OUTREACH_TOPIC + str(context["topic_slug"]))
        else:
            # A check-in teaches the timing with that one contact: one silent contact must not lower
            # check-ins with everyone, so a contact check-in feeds only ``reach_out:<contact>``.
            keys = [] if row.drive == "social" and row.type in CHECK_IN_TYPES else [f"{row.type}:{row.drive}"]
            if row.kind == "message" and row.entity_id:
                keys.append(f"reach_out:{row.entity_id}")
        return keys

    def _resolve_expectation(self, row: Optional[StoredInitiative], outcome: str,
                             check_result: Optional[bool]) -> None:
        if row is None or self.expectations is None or not row.expectation_id:
            return
        if outcome == "done":
            if objective_evidence.pending(row) and row.source_type in {"commitment", "reply_wait"}:
                return
            verdict = "miss" if check_result is False else "hit"
        elif outcome in {"failed", "expired", "denied", "cancelled"}:
            verdict = "miss"
        else:
            return
        try:
            self.expectations.store.resolve(row.expectation_id, verdict)
        except Exception as error:
            logger.warning("expectation %s not resolved (%s)", row.expectation_id, type(error).__name__)

    def _breaker_count(self, row: StoredInitiative, *, run: Any, error: Any, summary: Any,
                       result: Any) -> tuple[bool, str]:
        """Whether a failed task counts toward the breaker (3 in 24 h demote its class), and why not.

        A timeout fails the task (its concern, affect and lessons read the failure) but is not a
        wrong act: the worker was working when its run's budget ran out, a sizing miss the breaker
        cannot fix by demoting the mind for 72 hours. It counts once a retry exists and timed out
        too with nothing new to show (no report summary or structured result beyond what an earlier
        run left): a worker that spends whole runs without progress is a fault to stop. Any other
        failure counts as before.
        """
        if not timed_out(run, error):
            return True, ""
        earlier = [item for item in self.store.get_history(row.id, limit=100) if item.action == "run_failed"]
        if not earlier:
            return False, "timed out on its only run"
        seen = {str((item.details or {}).get(key) or "").strip() for item in earlier for key in ("summary", "error")}
        text = str(summary or "").strip()
        if (text and text not in seen) or (isinstance(result, dict) and result):
            return False, "timed out after progress on its retry"
        return True, "timed out on a retry with no progress"

    def _breaker(self, row: StoredInitiative) -> None:
        state = self.authority.breaker_state(row.cls or "internal")
        if not state.get("tripped"):
            return
        note, created = self.store.create_intention(
            kind="note", type=f"breaker_trip:{row.cls}", title=f"breaker tripped for {row.cls}",
            drive="upkeep", cls="internal", decision="act", decision_reason=(
                f"{state['failures']} failures within the window; {row.cls} asks until {state['until']}"),
            status="done", dedup_key=f"breaker_trip:{row.cls}:{state['until']}", hermes_kind="none",
            created_at=self.clock())
        if created == "created":
            self.store.transition(note.id, "done", action="breaker_trip", outcome="done", verified="none",
                                  completed_at=self.clock(), at=self.clock())
            if callable(self.on_breaker_trip):
                self.on_breaker_trip(row.cls, state)

    @staticmethod
    def finding_audience(row: StoredInitiative) -> str:
        """Who a view formed from this finding may reach: ``all`` only for research into an interest
        of the agent's own. An owner's question, a goal step, an investigation of work done for the
        owner, or an interest the owner's own words raised (evidence from the owner's turns, claims or
        appraisals) is the owner's."""
        context = row.context if isinstance(row.context, dict) else {}
        raised = any(str(ref).startswith(OWNER_EVIDENCE) for ref in context.get("evidence") or [])
        return "all" if row.type == "research" and not raised else "owner"

    @staticmethod
    def _topic(row: StoredInitiative) -> str:
        context = row.context if isinstance(row.context, dict) else {}
        return str(context.get("topic") or context.get("concern") or row.description)[:120]

    @classmethod
    def _finding(cls, row: StoredInitiative, summary: str) -> str:
        text = " ".join(str(summary).split())[:FINDING_CHARS]
        if objective_evidence.pending(row):
            return f"An unverified report about {cls._topic(row)}: {text}"
        return f"What I learned about {cls._topic(row)}: {text}"

    @staticmethod
    def _result(row: StoredInitiative, summary: str) -> str:
        text = " ".join(str(summary).split())[:RESULT_CHARS]
        if objective_evidence.pending(row):
            return f"Unverified task report for '{Autobiography.name(row)}': {text}"
        return f"What my task '{Autobiography.name(row)}' came to ({row.outcome}): {text}"

    def _lineage(self, row: StoredInitiative) -> Optional[Sequence[str]]:
        """The source turns the memory entries of ``row`` are bound to, so erasing one erases them: those of an
        idea that started by itself (``mind.ideas.Ideas.lineage``; None once they are no longer current), none for
        any other work."""
        engine = getattr(self.store, "_ideas", None)
        return engine.lineage(row) if engine is not None else ()

    @staticmethod
    def _narrate(row: StoredInitiative, check_result: Optional[bool]) -> str:
        what = {"task": "task", "message": "message", "goal": "goal", "note": "note"}.get(row.kind or "", "intention")
        text = f"My {what} '{Autobiography.name(row)}' ended {row.outcome}"
        if row.hermes_ref:
            text += f" ({row.hermes_ref})"
        review = (row.result_metadata or {}).get("research_review")
        if review and "assessment" in review:
            # A rejected or unsupported finding stays in its audit row. Never echo it into recall.
            text += f". Report assessment: {review['assessment']}"
        elif row.result:
            text += f": {str(row.result)[:300]}"
        if objective_evidence.pending(row):
            text += ". Worker report only. The objective remains unverified."
        elif review and check_result is True:
            text += ". The check covered report structure only."
        elif check_result is True:
            text += ". The check confirmed it."
        elif check_result is False:
            text += ". The check found it not achieved."
        elif row.verified == "hermes_failure":
            text += ". Hermes reported the failure."
        else:
            text += ". Unverified."
        return text


__all__ = ["Autobiography", "BODY_VERIFIERS", "CHECK_NOT_PASSED", "ELAPSED", "FINDING_TYPES", "IMPLICIT_VERDICT",
           "OPERATORS", "OWNER_ANSWER_PATHS",
           "Outcomes", "STATUS_TO_OUTCOME", "TERMINAL_OUTCOMES", "VERDICTS", "VERIFIERS", "WITHDRAWN", "evaluate_check",
           "hermes_reason", "invalidation_reason", "owner_answer", "report_line"]
