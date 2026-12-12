"""Structural review of a research sequence using the existing intention history.

The worker's source descriptions are leads, never independent verification.
Only store references and assessments in a review. Read the actual findings
from their original rows so an owner's correction invalidates a chain.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

HANDOFF = 480
NEGATIVE = {"wrong", "not_useful", "dismissed"}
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


def read(summary, result):
    """Prefer structured fields. Older inline reports remain usable without a separate source field."""
    text = (summary or "").strip()
    fields = {k.lower(): v for k, v in FIELDS.findall(text)}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, dict):
            fields = parsed
        else:
            fields = {}
    if isinstance(result, dict):
        fields.update(result)
    raw = fields.get("evidence", fields.get("source"))
    if isinstance(raw, list):
        raw = ", ".join(filter(None, map(_value, raw[:4])))
    evidence = _value(raw)
    finding = _value(fields.get("finding"))
    missing = ("evidence" in fields or "source" in fields) and not evidence
    circular = bool(evidence) and finding.casefold().rstrip(".") == evidence.casefold().rstrip(".")
    return Report(finding, evidence, _value(fields.get("gap")), missing or circular)


def accepted(row):
    if (row.status != "done" or row.outcome != "done" or row.verified not in {"check", "owner"}
            or row.verdict in NEGATIVE):
        return None
    report = read(row.result, (row.result_metadata or {}).get("result"))
    return report if report.usable else None


def checkpoint(plan, steps):
    """Accept only a contiguous prefix. A late correction also invalidates dependent results."""
    refs, cited, gaps = [], [], []
    review = {"planned": len(plan), "accepted": refs, "cited": cited, "gaps": gaps}
    for index, row in enumerate(steps):
        pos = (row.context or {}).get("plan_step")
        if index >= len(plan) or type(pos) is not int or pos != index:
            review["stopped"] = "missing step"
            break
        report = accepted(row)
        if not report:
            if row.verdict in NEGATIVE:
                review["stopped"] = "corrected finding"
            elif row.outcome and row.outcome != "blocked":
                assessment = ((row.result_metadata or {}).get("research_review") or {}).get("assessment")
                review["stopped"] = {
                    "missing_finding": "missing finding", "unsupported": "missing support",
                    "prerequisite_lost": "invalidated prerequisite", "repeated": "repeated finding",
                }.get(assessment, "incomplete step")
            break
        refs.append(row.id)
        if report.evidence:
            cited.append(row.id)
        if report.gap:
            gaps.append(row.id)
    return review


def review_line(checkpoint):
    """Reference the original reports in durable memory, without reasserting their contents."""
    steps = checkpoint["accepted"]
    latest = f" Latest report: {steps[-1]}." if steps else ""
    reason = f" Stopped for {checkpoint['stopped']}." if checkpoint.get("stopped") else ""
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
