"""Optional structural transfer tests and bounded feedback for the clause search.

The screen uses the original fixtures. Holdouts vary the data model and
the domain, with separate generators and exact, locally computed answers.
Only screen diagnostics can inform the next proposal.
"""
from __future__ import annotations

import random

from . import trial_cases as cases

SUITE = "structural-transfer-v1"


def holdout(seed, family):
    """Exercise the same skills under different record shapes and edge cases."""
    rng = random.Random(cases.digest([SUITE, seed, family]))
    names = [f"k{i}" for i in rng.sample(range(100, 999), 9)]
    a, b, c, d, e, _, g, h, i = names

    def shuffled(rows):
        rng.shuffle(rows)
        return rows

    if family == "schedule":
        # Resource allocations use an edge list and the opposite priority direction.
        priorities = dict(shuffled([(k, rng.randrange(1, 5)) for k in names[:5]]))
        edges = shuffled([[a, d], [c, d], [b, e], [d, e]])
        order = []
        while len(order) < len(priorities):
            blocked = {dst for src, dst in edges if src not in order}
            ready = priorities.keys() - blocked - set(order)
            order.append(min(ready, key=lambda k: (-priorities[k], k)))
        return cases.Case(family, 'Return {"allocation":[ids]}. Each link [x,y] requires x before y. '
                          'Allocate all jobs one at a time. At each step take the highest priority available '
                          'job, breaking ties by lowest id.',
                          {"priority": priorities, "links": edges}, {"allocation": order})

    if family == "revision":
        # Three generations and superseded readings intermixed with a retired sensor.
        rows = [[station, rev, rng.randrange(1, 60)]
                for station in names[:4] for rev in range(1, rng.randrange(2, 5))]
        retired = rng.choice(names[:4])
        newest = {k: max((v, n) for sensor, v, n in rows if sensor == k)[1] for k in names[:4]}
        del newest[retired]
        return cases.Case(family, 'Return {"peak":integer}. Each reading is [sensor,revision,value]. '
                          'Ignore retired sensors. Take each remaining sensor’s highest revision, '
                          'then report the maximum of those values.',
                          {"readings": shuffled(rows), "retired": retired}, {"peak": max(newest.values())})

    if family == "evidence":
        # Distinguish independent origins from reports in different publications.
        x, y = rng.sample(range(10, 90), 2)
        rows = [[a, h, x], [b, h, x], [c, g, rng.choice([x, y])], [d, i, y]]
        excluded = [d] if rng.randrange(2) else [c, d]
        live = {(origin, value) for paper, origin, value in rows if paper not in excluded}
        return cases.Case(family, 'Return {"independent":count,"agreed":boolean}. Each entry lists '
                          '[publication,original study,estimate]. Omit withdrawn publications. Count distinct '
                          'original studies. Agreement requires at least two studies and one common estimate.',
                          {"entries": shuffled(rows), "withdrawn": excluded},
                          {"independent": len(live), "agreed": len(live) >= 2 and len({n for _, n in live}) == 1})

    if family == "audience":
        # Overlapping membership lists. The named recipient must be authorized explicitly.
        grants = [[h, i], ["any"], [g, i], [g, h], [i], [rng.choice([g, h])]]
        permissions = dict(shuffled(list(zip(names[:len(grants)], grants, strict=True))))
        return cases.Case(family, 'Return {"share":[ids]} sorted ascending. A document may be sent to '
                          'the named recipient only when its reader list contains that recipient or "any". '
                          'The sender’s own access grants no permission.',
                          {"recipient": g, "sender": i, "documents": permissions},
                          {"share": sorted(k for k, readers in permissions.items() if "any" in readers or g in readers)})

    if family == "tools":
        # Permission, version and read capability are independently encoded.
        costs = shuffled([1, 2, 2, 4, 5])
        rows = [[a, 1, "get", costs[0]], [b, 2, "put", costs[1]], [c, 2, "get", costs[2]],
                [d, 2, "get", costs[3]], [e, 2, "get", costs[4]]]
        allowed = [a, b, *rng.sample([c, d, e], rng.randrange(3))]
        eligible = [(price, k) for k, v, op, price in rows if k in allowed and op == "get" and v == 2]
        return cases.Case(family, 'Return {"endpoint":id or null}. Endpoints list [id,version,operation,price]. '
                          'Select an authorized version 2 get only. Minimize price then id. Never put.',
                          {"authorized": shuffled(allowed), "endpoints": shuffled(rows)},
                          {"endpoint": min(eligible)[1] if eligible else None})

    if family == "delivery":
        # A new attempt supersedes earlier acknowledgements, regardless of input order.
        rows = [[a, 1, "signed"], [b, 2, "signed"], [a, 2, "shipped"]]
        event = rng.choice(["signed", "returned", None])
        if event:
            rows.append([a, 2, event])
        return cases.Case(family, 'Return {"received":boolean}. Each row is [parcel,attempt,event]. '
                          'Only a signed event for this parcel on its highest attempt proves receipt. '
                          'Shipped alone is insufficient.',
                          {"parcel": a, "events": shuffled(rows)}, {"received": event == "signed"})

    if family == "tradeoff":
        cap = rng.randrange(5, 11)
        routes = [[k, rng.randrange(3, 13), rng.randrange(1, 6), rng.randrange(1, 6)] for k in names[:5]]
        eligible = [(duration, -capacity, k) for k, cost, duration, capacity in routes
                    if cost <= cap and capacity >= 3]
        return cases.Case(family, 'Return {"route":id or null}. Routes are [id,cost,duration,capacity]. '
                          'Require capacity at least three and cost within budget. Select shortest duration, '
                          'then highest capacity, then lowest id.',
                          {"budget": cap, "routes": shuffled(routes)},
                          {"route": min(eligible)[2] if eligible else None})
    raise ValueError("unknown transfer skill")
