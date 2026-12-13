"""Preserve an explicit owner project on work extraction already found.

An association never creates an item or supplies a party, deadline or grant.
Match a direct task phrase in this turn, even under a shared project heading.
No conversation search, model calls or persistence of the source text here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re

from colonymind.config import env_bool

from . import project_refs as refs
from .parties import party

MAX_AGE_SECONDS = 24 * 60 * 60
MAX_CLOCK_SKEW_SECONDS = 5 * 60


def enabled():
    return env_bool("COLONYMIND_PROJECT_CAPTURE") and env_bool("COLONYMIND_PROJECT_OWNERSHIP")


def direct(source: dict, text: str, when: datetime | None, now: float) -> bool:
    """Only a fresh, private, single speaker message, in full.

    Historical imports and session checkpoints already bypass commitment
    extraction. Do not inherit a scope from a replay, device or group either.
    """
    from colonymind.turns import group_chats
    if (source.get("scope") != "person" or source.get("group_session", True)
            or source.get("session_id") == "mind" or source.get("turn_id", "").startswith(("mind:", "hermes-history:"))
            or when is None or not -MAX_CLOCK_SKEW_SECONDS <= now - when.timestamp() <= MAX_AGE_SECONDS):
        return False
    users = [m for m in source["messages"] if m.get("role") == "user"]
    if len(users) != 1:
        return False
    message = users[0]
    for info in (message, message.get("metadata")):
        if isinstance(info, dict) and (group_chats.of_turn(info) is not None or any(
                info.get(key) for key in ("_observed_conversation", "provenance", "forwarded", "quoted"))):
            return False
    content = message.get("content")
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        if isinstance(block, dict) and block.get("type") in ("text", "input_text"):
            content = block.get("text")
    return content == text


# A heading must stand at the front. A trailing tag, name or URL binds a
# single clause only. Avoid attaching subsequent unrelated sentences to it.
_URL = re.compile(r"https?://\S+")
_UNCERTAIN = re.compile(
    r"""[<>"“”‘«»`?]|(?<!\w)['’]|['’](?!\w)|\b(?:not|never|no|don['’]t|won['’]t|cancel|ignore|"""
    r"except|instead|unrelated|separately|elsewhere|but|while|if|maybe|might|perhaps|example|"
    r"said|says|asked|wrote|quote|quoted|forwarded|fwd|archived|transcript|yesterday)\b")
_VERBS = (r"(?:review|check|compare|verify|prepare|draft|finish|complete|plan|schedule|update|test|run|"
          r"write|build|fix|investigate|research|follow up|track|audit|confirm|collect|organize|reconcile)")
_ACTION = re.compile(r"^(?:please\s+)?(?:remind me|i(?:['’]ll| will| need to| have to)|" + _VERBS + r")\b")
_MODIFIER = re.compile(r"\b" + _VERBS + r"(?: the)?$")
_SKIP = frozenset("a an the to for in on by at me i ll will please remind reminder my need have owner "
                  "assistant today tomorrow tonight this next monday tuesday wednesday thursday friday "
                  "saturday sunday".split())


# Match a clock or weekday at the edge of a request. These are lexical
# cues only. Capture keeps the extractor's original date, wording and parties.
_DAY = r"(?:(?:on\s+)?(?:today|tonight|tomorrow|(?:next\s+)?(?:mon|tues|wednes|thurs|fri|satur|sun)day))"
_CLOCK = r"(?:(?:at|by)\s+)?(?:noon|midnight|(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*[ap]m)?|(?:1[0-2]|0?[1-9])\s*[ap]m)"
_TIME = rf"(?:{_DAY}(?:\s+{_CLOCK})?|{_CLOCK}(?:\s+{_DAY})?)"
_LEADING_TIME = re.compile(rf"^{_TIME}(?:,\s*|\s+)(?=\w)")
_REMIND = re.compile(rf"^(?:please\s+)?remind me(?:\s+{_TIME})?\s+to\s+")


def _request(part: str) -> tuple[str, bool]:
    """Leave task content untouched. Temporal phrases alone cannot name a project."""
    body = _LEADING_TIME.sub("", part, count=1)
    reminder = _REMIND.match(body)
    return (body[reminder.end():], True) if reminder else (body, False)


def _words(text: str) -> str:
    return " ".join(word for word in re.findall(r"\w+", text) if word not in _SKIP)


def _strip(text: str, project: str) -> str | None:
    """Remove matching references, reject any conflicting reference of any type."""
    for pattern in (refs.LABEL, _URL):
        for match in pattern.finditer(text):
            if refs.key(match[0]) != project or (pattern is _URL and not refs.REPO.match(match[0])):
                return None
        text = pattern.sub(" ", text)
    names = {key: pattern for key, pattern in refs.names().items() if pattern.search(text)}
    if names.keys() - {project}:
        return None
    return names[project].sub(" ", text) if names else text


def conflicts(metadata: dict | None, text: str | None) -> bool:
    """A different explicitly named project vetoes a proposed update. Never select a target here."""
    existing = refs.key("", metadata)
    return bool(existing and text and _strip(text.casefold(), existing) is None)


@dataclass(frozen=True)
class Scope:
    project: str
    tasks: tuple[str, ...]
    reminders: tuple[str, ...] = ()

    def matches(self, description: str, *, owner_reminder: bool = False) -> bool:
        body = _strip(description.casefold(), self.project)
        candidates = self.tasks
        # An extractor may paraphrase the owner's "remind me" in third person.
        # Keep the check local to that reminder. Never discard object pronouns
        # from the actual task or treat a request for someone else as the owner.
        if owner_reminder and body and (prefix := re.match(r"^\s*remind them to\s+", body)):
            candidates = self.reminders
            body = body[prefix.end():]
        words = _words(body or "")
        return " " in words and any(f" {words} " in f" {task} " for task in candidates)


def scope(text: str | None, *, multiple: bool = False) -> Scope | None:
    if not text or len(text) > 2048:
        return None
    text = text.strip().casefold()
    project = refs.key(text)
    if (not project or len(project) > 96 or not re.fullmatch(r"[\w][\w ./-]*", project)
            or _UNCERTAIN.search(text)):
        return None
    stripped = _strip(text, project)
    if stripped is None:
        return None
    labels = list(refs.LABEL.finditer(text))
    if labels:
        if len(labels) != 1:
            return None
        label = labels[0]
        heading = label.start() == 0
        if not heading and text[label.end():].strip(" .!"):
            return None
        body = stripped.strip(" \n\t:,")
    else:
        # A configured name alone in background prose is insufficient.
        marker = _URL if refs.REPO.search(text) else refs.names().get(project)
        if not marker or len(matches := list(marker.finditer(text))) != 1:
            return None
        start, end = matches[0].span()
        before, after = text[:start].strip(), text[end:].strip()
        if before in ("", "for", "for project", "project", "on") and after.startswith((":", ",")):
            body = after[1:].strip()
        elif re.search(r"\b(?:for|in|on|project)$", before):
            body = before + " " + after
        elif marker is not _URL and _MODIFIER.search(before) and after[:1].isalpha():
            body = before + " " + after
        else:
            return None
        heading = False
    # Multiple tasks must each stand on their own under one leading explicit
    # tag. A quote, other reference or narrative line invalidates the scope.
    if "[" in body or "]" in body or (not heading and (multiple or re.search(r"\b(?:and|also|then|or)\b", body))):
        return None
    body = re.sub(r"(?m)^[ \t]*\d+[.)][ \t]+", "", body)
    parts = [p.strip() for p in re.split(r"[;\n]|(?<=[.!])\s+", body) if p.strip()]
    if not 1 <= len(parts) <= (8 if heading else 1):
        return None
    tasks, reminders = [], []
    for part in parts:
        part = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", part)
        request, reminder = _request(part)
        if not reminder and not _ACTION.match(request):
            return None
        tasks.append(_words(request))
        if reminder:
            reminders.append(tasks[-1])
    return Scope(project, tuple(tasks), tuple(reminders))


def _corroborates(text: str, description: str, project: str) -> bool:
    """Keep a name already on the task when the same owner clause supports it.

    Description and source must agree independently about both the project and
    the task. This path cannot infer a missing project. Only the narrower Scope
    path may supply one. Neither path changes the parties or any task wording.
    """
    if (not text or len(text) > 2048 or refs.key(text) != project
            or _UNCERTAIN.search(text.casefold().rstrip("?")) or _strip(text.casefold(), project) is None):
        return False
    body = _strip(description.casefold(), project)
    if not body:
        return False
    terms = _words(re.sub(r"^\s*remind them to\s+", "", body)).split()
    if len(terms) < 2:
        return False
    # A project heading or modifier may span a line wrap. Never join an
    # unrelated sentence, quotation or second named project into the evidence.
    for clause in re.split(r"(?<=[.!?;])\s+", text.strip()):
        part = clause.casefold()
        if refs.key(part) != project:
            continue
        if not (refs.LABEL.search(part) or refs.REPO.search(part)):
            marker = refs.names().get(project)
            if not marker:
                continue
            match = marker.search(part)
            left = part[:match.start()].strip()
            right = part[match.end():].strip()
            heading = not left and right.startswith((":", ",", "-", "—", "–"))
            if not heading and not re.search(r"\b(?:for|on|in|the)$", left):
                continue
        words = " " + _words(_strip(part, project) or "") + " "
        if " " + " ".join(terms) + " " in words:
            return True
    return False


def bind(metadata: dict, description: str, current: Scope | None, owner: str, *, source: str | None = None):
    """Only trusted capture supplies metadata.project_id, never model output."""
    metadata.pop("project_id", None)
    legacy = refs.key(description)
    if legacy:
        # Block uncorroborated fallback for stale, group and unrelated turns.
        metadata["project_id"] = None
    if (metadata.get("kind") not in (None, "reminder", "answer")
            or any(metadata.get(k) for k in ("recipient", "grant", "content", "reschedule"))):
        return
    obligor, other = (party(metadata.get(k), owner_names=[owner]) for k in ("obligor", "counterpart"))
    if obligor not in (None, "owner", "assistant"):
        return
    if (source and legacy and other in (None, "owner", "assistant", legacy)
            and _corroborates(source, description, legacy)):
        metadata["project_id"] = legacy
        return
    owner_reminder = metadata.get("kind") == "reminder" and other is None and obligor in (None, "owner")
    if (current and other in (None, "owner", "assistant")
            and current.matches(description, owner_reminder=owner_reminder)):
        metadata["project_id"] = current.project
