"""Summarize actionable work separately from outcomes awaiting review."""
from collections import Counter

ACTIVE = {"reserved", "dispatched", "running", "checking", "integrating"}


def _priority(hand, decisions):
    if hand["id"] in decisions or hand["state"] == "unknown_effect":
        return 0
    if hand["state"] in ACTIVE:
        return 1
    if hand["task_state"] in {"open", "waiting"}:
        return 2
    return 3


def _summary(active, obligations, overdue):
    states = Counter(row["task_state"] for row in obligations)
    pending = states["open"] + states["waiting"]
    parts = [f"Your hands: {active} active. Updates owed on {pending} open or waiting tasks."]
    history = [f"{states[state]} {state}" for state in ("done", "failed", "cancelled") if states[state]]
    if history:
        parts.append("Unresolved receipt records: " + ", ".join(history) + ". Verify delivery before resending.")
    if overdue:
        parts.append(f"{len(overdue)} overdue.")
    return " ".join(parts)


async def render_digest(self, body):
    hands = await self.all("SELECT h.*, t.state AS task_state, t.obligation_id, t.owner_spoke_since "
                          "FROM hands h JOIN tasks t ON t.id=h.task_id "
                          "WHERE t.state IN ('open','waiting') OR h.state IN ('reserved','dispatched','running','checking','integrating') "
                          "OR t.obligation_id IN (SELECT id FROM obligations WHERE state IN ('open','result_ready','reviewed','accepted')) "
                          "ORDER BY h.created_at DESC, h.rowid DESC")
    # Get the intent timestamp in one query even with many historical obligations.
    obligations = await self.all(
        "SELECT o.*, t.state AS task_state, t.intents, t.intent_version FROM obligations o "
        "JOIN tasks t ON t.id=o.task_id WHERE o.state IN ('open','result_ready','reviewed','accepted')")
    scope = body.session if getattr(body, "session_only", False) else None
    if scope:
        # Filter before counts, overdue checks and the text budget. Omit orphan
        # obligations whose audience cannot be established from an owned hand.
        hands = [row for row in hands if row["parent_session"] == scope]
        task_ids = {row["task_id"] for row in hands}
        obligations = [row for row in obligations if row["task_id"] in task_ids]
    questions = await self.all("SELECT * FROM questions WHERE state='open'")
    permits = await self.all("SELECT * FROM permits WHERE state IN ('waiting','granted')")
    forgotten = {hand['task_id'] for hand in hands if self.parent_forgotten(hand)}
    hands = [hand for hand in hands if hand['task_id'] not in forgotten]
    obligations = [item for item in obligations if item['task_id'] not in forgotten]
    items, lines, seen = [], [], set()
    active = sum(h["state"] in ACTIVE for h in hands)
    overdue = {o["id"] for o in obligations if o["task_state"] != "cancelled" and self.obligation_overdue(o, o)}
    choices = {row["hand_id"] for row in questions + permits}
    hands.sort(key=lambda hand: _priority(hand, choices))
    for hand in hands:
        text = f"{hand['name']} ({hand['kind']}, {hand['role'] or 'unrouted'}): {hand['state']}"
        if hand["outcome"] and hand["outcome"] != hand["state"]:
            text += "; " + hand["outcome"]
        evidence = hand["evidence"]
        if evidence:
            text += f"; {evidence['level']} {evidence['scope']['kind']}"
        if hand["owner_spoke_since"]:
            text += "; Owner wrote since this started"
        if hand["obligation_id"] in overdue:
            text += "; answer overdue"
        question = next((q for q in questions if q["hand_id"] == hand["id"]), None)
        if question:
            text += "; asked: " + (question["text"] or "")
        permit = next((p for p in permits if p["hand_id"] == hand["id"]), None)
        if permit:
            text += "; awaiting approval"
        if hand["state"] == "unknown_effect":
            effect = await self.one("SELECT tool, call_hash FROM effects WHERE hand_id=? AND done_at IS NULL ORDER BY intent_at DESC LIMIT 1", (hand["id"],))
            if effect:
                text += f"; unconfirmed {effect['tool']} ({effect['call_hash'][:12]})"
            probe = hand["decisions"].get("probe")
            if probe:
                details = probe["scope"].get("details", {})
                text += "; probe: " + str(details.get("output") or details.get("error") or "no output").replace("\n", " ")
        items.append({"task_id": hand["task_id"], "hand_id": hand["id"], "obligation_id": hand["obligation_id"],
                      "question_id": question["id"] if question else None, "permit_id": permit["id"] if permit else None,
                      "evidence": evidence, "text": text})
        # Retain every result for explicit review. Repeated attempts and
        # cancelled projects should not crowd out work still in progress.
        if hand["id"] in choices or (hand["task_id"] not in seen and hand["task_state"] != "cancelled"):
            lines.append(text)
        seen.add(hand["task_id"])
    for obligation in obligations:
        if obligation["task_id"] in seen:
            continue
        text = f"{obligation['task_id']}: {obligation['state']}; Owner has not been told"
        if obligation["id"] in overdue:
            text += "; answer overdue"
        items.append({"task_id": obligation["task_id"], "obligation_id": obligation["id"], "text": text})
        lines.append(text)
    scope_fields = {"scope_session": scope} if scope else {}
    if not items:
        return {"text": "", "items": [], "cursor": body.cursor, **scope_fields}
    limit = min(900, self.config["digest"]["max_chars"])
    text = _summary(active, obligations, overdue)
    for n, line in enumerate(lines):
        remaining = len(lines) - n
        suffix = f"\n{remaining} more; /hands."
        candidate = text + "\n- " + line
        if len(candidate) + len(suffix) > limit:
            text += suffix
            break
        text = candidate
    return {"text": text[:limit], "items": items, "cursor": self.now(), **scope_fields}


async def digest(body):
    from .controller import get_controller
    return await (await get_controller()).digest(body)
