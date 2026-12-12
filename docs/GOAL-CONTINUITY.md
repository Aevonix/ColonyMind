# Resuming unresolved research

Set `COLONYMIND_GOAL_CONTINUITY=1` to revisit a question when an owner's interest comes up again. The default is off. Only a cited gap in the last accepted report or an inconclusive [independent check](RESEARCH-REVIEW.md) qualifies. A conflict sends the question back for new evidence without either proposed answer. An ordinary settled topic keeps its existing behavior.

The scheduler waits at least seven days after closure, follows at most three successor goals and ends the chain eight weeks after initial adoption. Each review needs an available goal slot and a fresh authorization. It uses two ordinary steps plus the independent check when enabled. If there is no room for these tasks, the review waits. No extra planner call or separate timer is required.

A stable key based on the preceding goal prevents two reviews from adopting the same predecessor. Each review carries IDs for the earlier goals and supporting steps, a digest of each unresolved issue and the original deadline. A repeated issue ends the chain. Losing the underlying interest or correcting an earlier finding invalidates dependent work before the next dispatch and blocks a stale conclusion.

The `progress` field on a rendered goal gives the root ID, round, stage, current step ID when present, last completion time or initial creation time, review deadline and a flag for the last 48 hours. The existing goal horizon still applies to each round. Switching the feature off stops new adoptions. Checks on already adopted reviews stay in force.

Run `python -m pytest tests/test_goal_continuity.py` from `sidecar` for restart, correction, disagreement, duplicate and time-bound cases.
