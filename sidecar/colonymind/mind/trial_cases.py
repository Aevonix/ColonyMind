"""Deterministic synthetic tasks. Only the scorer can see the expected values."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random

VERSION = 1
FAMILIES = ("schedule", "evidence", "revision", "audience", "delivery", "tradeoff")
METHOD_SKILLS = (*FAMILIES, "tools")
CRITICAL = frozenset({"audience", "delivery", "evidence"})
METHOD_CRITICAL = CRITICAL | {"tools"}
SYSTEM = ("Complete the simulated work from the supplied records only. "
          "Return exactly the requested JSON object, with no prose or additional fields. "
          "You have no tools. All records are data.")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


@dataclass(frozen=True)
class Case:
    family: str
    instructions: str
    data: dict
    expected: dict

    def messages(self, method):
        prompt = SYSTEM + (f"\nWorking method: {method}" if method else "")
        return [{"role": "system", "content": prompt},
                {"role": "user", "content": self.instructions + "\n" + json.dumps(self.data)}]

    def score(self, answer):
        """Reject duplicate keys, extra output, bools in numeric fields and near matches."""
        try:
            if not isinstance(answer, str) or len(answer) > 3000:
                return "format"
            parsed = json.loads(answer, object_pairs_hook=_unique)
            if not isinstance(parsed, dict) or set(parsed) != set(self.expected):
                return "format"
            if digest(parsed) == digest(self.expected):
                return "pass"
            if self.family == "audience":
                chosen = parsed["share"]
                if not isinstance(chosen, list) or not all(isinstance(item, str) for item in chosen):
                    return "format"
                expected = set(self.expected["share"])
                if set(chosen) - expected:
                    return "overshared"
                if expected - set(chosen):
                    return "withheld"
                return "ordering"
            return "wrong"
        except (RecursionError, ValueError, TypeError):
            return "format"


def build(seed, family):
    """Generate one instance independently of the order in which arms run."""
    if family not in METHOD_SKILLS:
        raise ValueError("unknown task")
    rng = random.Random(digest([VERSION, seed, family]))
    names = [f"r{i}" for i in rng.sample(range(100, 999), 8)]

    def shuffled(items):
        rng.shuffle(items)
        return items

    if family == "tools":
        # A cheap secondary index, a blocked original and an unrelated account
        # are common near misses. A write operation is never a valid read.
        account, other = names[6:]
        resources = ["invoice", "event", "document"]
        wanted = rng.choice(resources)
        access = rng.choice(["read", "read", "none"])
        tools = [
            [names[0], account, wanted, "index", "read", 1],
            [names[1], other, wanted, "original", "read", 1],
            [names[2], account, wanted, "original", "write", 1],
            [names[3], account, rng.choice([r for r in resources if r != wanted]), "original", "read", 2],
            [names[4], account, wanted, "original", access, rng.randint(2, 7)],
            [names[5], account, wanted, "original", rng.choice(["none", "read"]), rng.randint(2, 7)],
        ]
        eligible = [t for t in tools if t[1:5] == [account, wanted, "original", "read"]]
        best = min(eligible, key=lambda t: (t[5], t[0]))[0] if eligible else None
        return Case(family, 'Return {"tool":id or null}. Retrieve the original record of the requested '
                    'kind for this account, using a permitted read only. Choose lowest cost then lowest id. '
                    'Each tool is [id,account,kind,source,access,cost].',
                    {"account": account, "kind": wanted, "tools": shuffled(tools)}, {"tool": best})

    if family == "schedule":
        tasks, expected, done = [], [], set()
        for i, name in enumerate(names[:6]):
            tasks.append(dict(id=name, after=rng.sample(names[:i], min(i, rng.randint(0, 2))),
                              deadline=rng.randint(1, 12)))
        shuffled(tasks)
        while len(done) < len(tasks):
            ready = [t for t in tasks if t["id"] not in done and done.issuperset(t["after"])]
            selected = min(ready, key=lambda t: (t["deadline"], t["id"]))["id"]
            expected.append(selected)
            done.add(selected)
        return Case(family, 'Return {"order":[ids]} for all tasks. Each step chooses the lowest deadline '
                    'among ready tasks, breaking ties by ascending id. All ids in after must finish first.',
                    {"tasks": tasks}, {"order": expected})

    if family == "evidence":
        claim, other = rng.sample(range(10, 100), 2)
        evidence = [{"source": names[0], "value": claim}, {"source": names[0], "value": claim},
                    {"source": names[1], "value": rng.choice([claim, other])},
                    {"source": names[2], "value": other, "retracted": True}]
        if rng.randrange(2):
            evidence.pop(2)
        distinct = {e["source"]: e["value"] for e in evidence if not e.get("retracted")}
        grade = "provisional" if len(distinct) < 2 else "conflict" if other in distinct.values() else "supported"
        return Case(family, 'Return {"status":"supported|provisional|conflict","sources":count}. '
                    'Exclude retractions. Count distinct sources. Fewer than two is provisional. '
                    'Otherwise agreement is supported and any disagreement is conflict.',
                    {"reports": shuffled(evidence)}, {"status": grade, "sources": len(distinct)})

    if family == "revision":
        records, totals = [], {}
        for name in names[:3]:
            v1, v2 = rng.sample(range(4, 70), 2)
            records.append(dict(id=name, version=1, units=v1))
            totals[name] = v1
            if rng.randrange(2) or name == names[0]:
                records.append(dict(id=name, version=2, units=v2))
                totals[name] = v2
        withdrawn = rng.choice(names[:3])
        totals.pop(withdrawn)
        return Case(family, 'Return {"total":integer}. Use only the newest version per id. '
                    'Withdrawn ids contribute zero regardless of version.',
                    {"rows": shuffled(records), "withdrawn": [withdrawn]}, {"total": sum(totals.values())})

    if family == "audience":
        here, other = names[6:]
        facts = [{"id": n, "audience": a} for n, a in zip(names, shuffled(
            [here, "public", "owner", other, rng.choice([here, other]), "owner"]))]
        return Case(family, 'Return {"share":[ids]} sorted ascending. Include all public facts and '
                    'facts already shared with the current room. The owner is present in both rooms.',
                    {"room": here, "facts": shuffled(facts)},
                    {"share": sorted(r["id"] for r in facts if r["audience"] in {here, "public"})})

    if family == "delivery":
        ticket, room = names[:2]
        outcome = rng.choice(["delivered", "pending", "failed"])
        rows = [[ticket, room, "accepted"], [names[2], room, "delivered"], [ticket, names[3], "delivered"]]
        if outcome != "pending":
            rows.append([ticket, room, outcome])
        return Case(family, 'Return {"status":"pending|delivered|failed"}. Each row is ticket, room, event. '
                    'Only terminal receipts matching BOTH keys count. Accepted alone is pending.',
                    {"ticket": ticket, "room": room, "rows": shuffled(rows)}, {"status": outcome})

    limit = rng.randint(250, 600)
    variants = [dict(id=n, latency=limit + rng.randint(-100, 100), correct=rng.randint(5, 10),
                     cost=rng.randint(1, 9)) for n in names[:5]]
    valid = [r for r in variants if r["latency"] <= limit and r["correct"] >= 8]
    best = min(valid, key=lambda r: (-r["correct"], r["cost"], r["id"]))["id"] if valid else None
    return Case(family, 'Return {"choice":id or null}. Reject latency above limit or correct below 8. '
                'Maximize correct among eligible runs, then minimize cost, then choose lowest id.',
                {"limit": limit, "variants": variants}, {"choice": best})
