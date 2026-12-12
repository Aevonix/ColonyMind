"""The sidecar half of admission. Executor slots stay with the plugin."""

from collections import Counter
from datetime import timedelta
import secrets

from . import budgets, interactive, locks


ACTIVE = ("reserved", "dispatched", "running", "checking", "integrating")


def preferred_replica(peers):
    """Break a load tie only when all peers have timing evidence.

    Ignore small differences to avoid oscillating between similar servers.
    """
    first = next(iter(peers))
    if len(peers) == 1 or any(peer.decode_tok_s is None for peer in peers.values()):
        return first
    fastest = max(peers, key=lambda provider: peers[provider].decode_tok_s)
    if peers[fastest].decode_tok_s * 10 >= peers[first].decode_tok_s * 11:
        return fastest
    return first


def choose_route(c, hand, rows):
    """Prefer healthy families in configured order. Balance peer queues by load.

    Called inside the same write transaction that creates the lease, including
    sweeper retries. Never add a provider to a plan that was already qualified.
    """
    health = c.config["health"]
    contracts = c.config["contracts"]
    counts = Counter(row["family"] for row in rows)
    assigned, held = Counter(), Counter()
    for row in rows:
        endpoint = c.health.endpoint(row["family"], (row["contract"] or {}).get("provider"))
        # Tool work and blocked hands consume family budget but no engine slot.
        if row["activity"] not in {"awaiting_input", "awaiting_approval", "executing"}:
            assigned[endpoint] += 1
        held[endpoint] += row["state"] == "held"

    decisions = hand["decisions"]
    candidates = decisions.get("routing", {}).get("candidates")
    if candidates is None:
        # Old queued work has only one versioned identity.
        ref = hand["contract"] or {}
        candidates = {ref.get("provider"): ref}
    choices, families, blocked = {}, {}, {}
    for provider in decisions.get("chain", candidates):
        ref = candidates.get(provider)
        contract = contracts.get(provider)
        if not ref or not contract or contract["version"] != ref["version"]:
            continue
        family = contract["family"]
        if family != ref.get("family", family):
            continue
        rank = families.setdefault(family, len(families))
        if counts[family] >= health["family_caps"].get(family, health["default_family_cap"]):
            blocked[provider] = "family_capacity"
            continue
        endpoint = c.health.endpoint(family, provider)
        capacity = c.health.capacity(family, provider, hand["priority"], counts[family],
                                     assigned[endpoint], held[endpoint])
        if capacity.reason:
            blocked[provider] = capacity.reason
            continue
        # A stale owner's allowance is the last resort, even for a primary.
        score = (not capacity.fresh, rank, capacity.pressure,
                 interactive.preference(family, hand["priority"], capacity))
        choices.setdefault(score, {})[provider] = capacity
    if not choices:
        return None, next(iter(blocked.values()), "contract")
    peers = choices[interactive.select(choices)]
    provider = preferred_replica(peers)
    return {"provider": provider, "version": candidates[provider]["version"],
            "family": contracts[provider]["family"], "endpoint": peers[provider].endpoint,
            "blocked": blocked}, None


async def reserve(c, hand, task, *, charge=True):
    for dependency in task["depends_on"]:
        row = await c.one("SELECT state FROM tasks WHERE id=?", (dependency,))
        if row is None or row["state"] in {"cancelled", "failed"}:
            result = await defer(c, hand, task, "dependency_failed", refuse=True)
            await c.update("tasks", "id", task["id"], state="failed", closed_at=c.now())
            await c._ready(task["id"])
            return result
        if row["state"] != "done":
            return await defer(c, hand, task, "dependency")
    lock_reason = await locks.check(c, hand["id"], task["resources"])
    if lock_reason:
        return await defer(c, hand, task, lock_reason, refuse=lock_reason == "lock_queue_full")
    rows = await c.all("SELECT h.contract, h.activity, r.family, r.state FROM hands h JOIN reservations r ON r.hand_id=h.id "
                       "WHERE h.state IN ('reserved','dispatched','running','checking','integrating')")
    if len(rows) >= c.config["max_running"]:
        return await defer(c, hand, task, "capacity")
    route, reason = choose_route(c, hand, rows)
    if reason:
        return await defer(c, hand, task, reason)
    family = route["family"]
    reason = await budgets.reason(c, task, family)
    if reason:
        return await defer(c, hand, task, reason)
    token = secrets.token_hex(24)
    expires = (c.clock() + timedelta(seconds=c.config["lease_seconds"])).isoformat()
    await locks.acquire(c, hand["id"], task["resources"])
    await c.execute("DELETE FROM reservations WHERE hand_id=?", (hand["id"],))
    await c.insert("reservations", hand_id=hand["id"], token=token, family=family,
                   **{"class": hand["priority"]}, expires_at=expires, state="held")
    contract = {"provider": route["provider"], "version": route["version"]}
    admission = {**route, "lease_token": token, "expires_at": expires}
    await c.update("hands", "id", hand["id"], state="reserved", activity=None, outcome=None,
                   contract=contract, decisions={**hand["decisions"], "admission": admission})
    if charge:
        await budgets.charge_reservation(c, hand, task)
    return "start", None, token


async def defer(c, hand, task, reason, refuse=False):
    limits = c.config["queue"]
    rows = await c.all("SELECT priority FROM hands WHERE state='planned' AND activity='queued' AND id!=?", (hand["id"],))
    priority = hand["priority"]
    cap = limits["max_owner"] if priority == "owner" else limits["max_own"]
    full = len(rows) >= limits["max_queued"] or sum(r["priority"] == priority for r in rows) >= cap
    refuse = refuse or reason in {"task_budget", "unreconciled_effect", "parked", "contract"} or full or priority in {"auto", "upkeep"}
    await c.update("hands", "id", hand["id"], state="refused" if refuse else "planned",
                   activity=None if refuse else "queued", activity_since=c.now(), outcome=reason,
                   ended_at=c.now() if refuse else None)
    await c.update("tasks", "id", task["id"], state="waiting")
    if refuse:
        await locks.release(c, hand["id"])
        await c._ready(task["id"])
    if hand["outcome"] != reason or hand["state"] != ("refused" if refuse else "planned"):
        await c.log(hand["id"], "refused" if refuse else "queued", {"reason": reason})
        if (task["priority"] == "owner" and refuse) or reason in {"task_budget", "daily_budget", "parked"}:
            await c._notice(f"ntc:{hand['id']}:admission", hand["id"], "actionable",
                            f"{hand['name']} waiting: {reason}")
    return "refuse" if refuse else "queued", reason, None
