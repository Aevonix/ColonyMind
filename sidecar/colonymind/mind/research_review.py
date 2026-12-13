"""Structural review of a research sequence using the existing intention history.

The worker's source descriptions are leads, never independent verification.
Only store references and assessments in a review. Read the actual findings
from their original rows so an owner's correction invalidates a chain.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re

from . import research_replication as replication

HANDOFF = 480
EVIDENCE_VERSION = "research_evidence_version"
NEGATIVE = {"wrong", "not_useful", "dismissed"}
NO_SUPPORT = {"no evidence", "no evidence available", "no supporting evidence", "no source", "no support", "no sources",
              "insufficient evidence", "missing evidence", "evidence unavailable", "source unavailable"}
EMPTY = {"", "null", "none", "n/a", "unknown", "false", "blocked", "unavailable", "missing",
         "no evidence", "no source", "none available", "insufficient evidence", "not available"}
FIELDS = re.compile(r"(?im)^[ \t]*(?:[-*] )?[*_]*(finding|evidence|source|gap)[*_]*[ \t]*[:=][* \t]*([^\r\n]*)")


def _value(raw):
    if not isinstance(raw, str):
        return ""
    text = " ".join(raw.split())
    normalized = text.strip(" *_.`'\"").casefold()
    return "" if normalized in EMPTY or normalized.startswith("<") else text


@dataclass(frozen=True)
class Report:
    finding: str = ""
    evidence: str = ""
    gap: str = ""
    unsupported: bool = False
    evidence_items: tuple[str, ...] = ()

    @property
    def sources(self):
        """Retain citation boundaries for replication. Commas in record names and locators are data."""
        return self.evidence_items or (self.evidence,)

    @property
    def usable(self):
        return bool(self.finding) and not self.unsupported

    def memory(self, topic):
        lead = self.evidence[:180] or "unspecified"
        note = f"Worker report on {topic}: {self.finding[:360]} [source reported: {lead}]"
        return note + (f" Open gap: {self.gap[:100]}" if self.gap else "")

    def assess(self, earlier):
        """A repeat needs a distinct source. A new result can reuse an earlier source."""
        if not self.finding:
            return "missing_finding"
        if self.unsupported:
            return "unsupported"
        for step in earlier:
            previous = accepted(step)
            if not previous:
                return "prerequisite_lost"
            if (previous.finding.casefold().rstrip(".") == self.finding.casefold().rstrip(".")
                    and (not self.evidence or previous.evidence.casefold().rstrip(".") == self.evidence.casefold().rstrip("."))):
                return "repeated"
        return "source_supplied" if self.evidence else "report_only"


def _normalized(raw):
    """Ignore punctuation and formatting when checking support against the finding."""
    return " ".join(re.findall(r"[^\W_]+", raw.casefold())) if isinstance(raw, str) else ""


def _fields(text, required):
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    lines = [(k.lower(), v) for k, v in FIELDS.findall(text)]
    if not required:
        return dict(lines)
    # A revised answer does not inherit the preceding answer's citations.
    starts = [i for i, (key, _) in enumerate(lines) if key == "finding"]
    if len(starts) > 1:
        lines = lines[starts[-1]:]
    fields = dict(lines)
    key = "evidence" if "evidence" in fields else "source"
    items = [v for k, v in lines if k in {"evidence", "source"}]
    if len(items) > 1:
        # Keep a trailing disclaimer authoritative over preceding lines, including aliases.
        last = items[-1]
        fields[key] = items if _value(last) and _normalized(last) not in NO_SUPPORT else last
    return fields


def read(summary, result, *, context=None):
    """Use the step's saved policy for settlement and replay. Unversioned reports stay compatible."""
    required = (context or {}).get(EVIDENCE_VERSION) == 1
    fields = _fields((summary or "").strip(), required)
    if isinstance(result, dict):
        if required and "finding" in result:
            previous = _value(fields.get("finding"))
            if previous and not replication.same_answer(previous, _value(result["finding"])):
                # A structured correction follows the same rule as a second finding line.
                fields.pop("source", None)
                fields.pop("evidence", None)
        if required and "source" in result:
            fields.pop("evidence", None)  # An explicit structured source supersedes inline evidence.
        fields.update(result)
    raw = fields.get("evidence", fields.get("source"))
    finding = _value(fields.get("finding"))
    gap = fields.get("gap")
    if required:
        sources = raw if isinstance(raw, list) else [raw]
        invalid = NO_SUPPORT | EMPTY | {"n a", _normalized(finding)}
        # Preserve every cited identity for duplicate detection. Only the original
        # bounded prefix can provide affirmative evidence or reach the displayed answer.
        supported = tuple(s if _normalized(s) not in invalid else "" for s in map(_value, sources))
        evidence = ", ".join(filter(None, supported[:replication.MAX_SUPPORT]))
        # An explicit admission of missing support is different from a harmless "gap: none".
        missing = _normalized(gap) in NO_SUPPORT
        reported_gap = gap if missing else _value(gap)
        if (context or {}).get(replication.ROLE) in {replication.PRIMARY, replication.CHECK} and "gap" in fields:
            # A placeholder or explicit uncertainty must not be read as "none".
            if _normalized(gap) not in {"none", "n a", "no", "no gap", "no gaps"}:
                reported_gap = reported_gap or "unspecified gap"
            else:
                reported_gap = ""
        return Report(finding, evidence, reported_gap, missing or not evidence, supported)
    if isinstance(raw, list):
        raw = ", ".join(filter(None, map(_value, raw[:4])))
    evidence = _value(raw)
    missing = ("evidence" in fields or "source" in fields) and not evidence
    circular = bool(evidence) and finding.casefold().rstrip(".") == evidence.casefold().rstrip(".")
    return Report(finding, evidence, _value(gap), missing or circular)


def accepted(row):
    if (row.status != "done" or row.outcome != "done" or row.verified not in {"check", "owner"}
            or row.verdict in NEGATIVE):
        return None
    metadata = row.result_metadata or {}
    context = getattr(row, "context", None) or {}
    report = read(row.result, metadata.get("result"), context=context)
    if context.get(replication.ROLE) == replication.PRIMARY and metadata.get("worker_summary"):
        # Settlement joins the primary sources for display. Recover only the boundaries,
        # and only while the original report agrees with the current citation text.
        original = read(metadata["worker_summary"], metadata.get("result"), context=context)
        if original.unsupported and original.finding == report.finding:
            return None  # Older joined summaries could pair a revision with obsolete support.
        if original.evidence == report.evidence and len(original.sources) > 1:
            report = replace(report, evidence_items=original.sources)
    return report if report.usable else None


def assessment(row, report, earlier, receipt):
    """The independent check consumes original task rows, never the worker's own grade."""
    role = (row.context or {}).get(replication.ROLE)
    if role and row.hermes_ref and receipt != row.hermes_ref:
        return "same_run"
    if role != replication.CHECK:
        return report.assess(earlier)
    if not report.usable:
        return report.assess(())
    reports = [accepted(step) for step in earlier]
    if not reports or not all(reports):
        return "prerequisite_lost"
    return replication.compare(earlier, reports[-1], report, receipt,
                               prior_evidence=(s for entry in reports[:-1] for s in entry.sources))


def checkpoint(plan, steps):
    """Accept only a contiguous prefix. A late correction also invalidates dependent results."""
    refs, cited, gaps = [], [], []
    review = {"planned": len(plan), "accepted": refs, "cited": cited, "gaps": gaps}
    tagged = any(item.get(replication.ROLE) for item in plan)
    if tagged:
        review["replication"] = "pending"
    for index, row in enumerate(steps):
        pos = (row.context or {}).get("plan_step")
        if index >= len(plan) or type(pos) is not int or pos != index:
            review["stopped"] = "missing step"
            break
        role = plan[index].get(replication.ROLE)
        if tagged and (not role or role != (row.context or {}).get(replication.ROLE)
                       or (row.context or {}).get(EVIDENCE_VERSION) != 1):
            review.update(stopped="missing policy", replication="invalidated")
            break
        report = accepted(row)
        if report and role == replication.CHECK:
            # A previously good pair may no longer have distinct sources or a valid prerequisite.
            comparison = assessment(row, report, steps[:index], row.hermes_ref)
            review["replication"] = comparison
            if comparison != replication.CORROBORATED:
                review["stopped"] = replication.REASONS.get(comparison, "invalidated prerequisite")
                break
        if not report:
            if row.verdict in NEGATIVE:
                review["stopped"] = "corrected finding"
            elif row.outcome and row.outcome != "blocked":
                grade = ((row.result_metadata or {}).get("research_review") or {}).get("assessment")
                review["stopped"] = {
                    "missing_finding": "missing finding", "unsupported": "missing support",
                    "prerequisite_lost": "invalidated prerequisite", "repeated": "repeated finding",
                    **replication.REASONS,
                }.get(grade, "incomplete step")
                if tagged:
                    review["replication"] = grade if grade in replication.REASONS else "unresolved"
            break
        if role == replication.PROVISIONAL:
            review["replication"] = "provisional"
        refs.append(row.id)
        if report.evidence:
            cited.append(row.id)
        if report.gap:
            gaps.append(row.id)
    if tagged and review.get("stopped") and review["replication"] in {
            "pending", "prerequisite_lost", "corroborated", "provisional"}:
        review["replication"] = "invalidated"
    return review


def review_line(checkpoint):
    """Reference the original reports in durable memory, without reasserting their contents."""
    steps = checkpoint["accepted"]
    latest = f" Latest report: {steps[-1]}." if steps else ""
    reason = f" Stopped for {checkpoint['stopped']}." if checkpoint.get("stopped") else ""
    if "replication" in checkpoint:
        reason += f" Independent check: {checkpoint['replication']}."
    return (f"Research progress {len(steps)}/{checkpoint['planned']} at closure. "
            f"Sources supplied for {len(checkpoint['cited'])}. "
            f"Gaps reported in {len(checkpoint['gaps'])}." + reason + latest)


def handoff(steps):
    """Quote earlier evidence and open questions, keeping the total size bounded for long plans."""
    rows = list(steps)
    if len(rows) > 6:
        rows = [rows[0], *rows[-5:]]
    if not rows:
        return ""
    width = min(HANDOFF, 1200 // len(rows))
    lines = []
    for row in rows:
        report = accepted(row)
        if not report:
            return ""
        n = (row.context or {})["plan_step"] + 1
        lines.append(f"Step {n} ({row.id}): {report.finding[:width]}")
        lines.append(f"Source reported: {report.evidence[:100] or 'unspecified, check independently'}")
        if report.gap:
            lines.append(f"Gap: {report.gap[:96]}")
    return "\n".join(lines)
