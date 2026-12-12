# Incremental discovery for owner commitments

Enable `COLONYMIND_IDEA_DISCOVERY=incremental` on the sidecar to check for
useful owner work as a deadline approaches. The default `classic` mode runs
the existing combined refresh over connectors and the newest 16 open owner
commitments. Unset the variable or choose `classic` to return to that mode.
Change the setting on service restart. Turning the mind off still stops
scheduling.

## What gets considered

Each eligible tick inspects up to 256 recent open commitments for the owner.
A pending commitment may become relevant when its future deadline enters
the next 48 hours, even if neither the record nor its position has changed.
An undated record is eligible from one minute to 48 hours after creation.
Past deadlines, parked rows, reminders, notices, cadences, contact requests,
ready-to-send content and another person's promises stay outside this path.
The normal duty rules still handle reminders and rescheduling.

A prior duty or outreach intention suppresses optional work on that
commitment. This includes sent reminders and uncertain deliveries. The
source stays open until its ordinary resolution conditions are met.
Dismissed, active and completed offers suppress repeats across work
families. Changing a priority or mention count does not create a new
opportunity. A changed description or deadline can rearm an unserved item.

## Work and cost bounds

- Discovery selects up to four records per refresh, each at most 16,000
  serialized bytes. New evidence precedes retries. Within a group the
  nearest deadline wins, followed by priority and age.
- One ordinary idea synthesis call handles the batch. The existing copy
  repair allowance, token budget, source checks, card limits and task
  authority still apply. Connector synthesis keeps a separate refresh
  schedule. Incremental mode keeps connector evidence and commitment
  evidence in separate calls.
- A verified offer can prepare a comparison, checklist, brief or unsent
  draft. The existing authority decides whether it can start. The worker
  pull rechecks open status, revision, freshness and prior coverage. This
  path issues no messages and grants no additional permissions.
- Discovery waits ten minutes between attempted batches. A valid empty
  reply consumes the inspected revisions. A failed batch can retry once
  after 30 minutes behind fresh items. A blocked token budget leaves
  the evidence available for later.
- Under `ideas:refresh` in `mind_state`, `discovery` keeps up to 512 recent
  revision digests, 256 delayed retries and a cooldown time.
  `last_discovery` includes counts and call usage. The cursor contains no
  descriptions, recipient names or source IDs. When enabling discovery, a
  matching successful classic commitment-only batch seeds the cursor.
  Existing vault bindings and source withdrawal checks still apply.

The 256-row window is bounded. Move a distant, old obligation back into
the active set with its normal source workflow when needed. Discovery
makes no claim that every item will yield an offer.

Run `python -m pytest tests/test_idea_discovery.py` from the sidecar directory
to exercise the clock, store, synthesis, approval and worker pull paths
with synthetic inputs.

## Optional project planning

Set `COLONYMIND_PROJECT_OWNERSHIP=1` alongside incremental discovery and
restart the sidecar. The default is off. When two or more pending owner
commitments share a project, the mind can prepare a private plan for their
next step. It looks for work that can move now, supported dependencies,
blockers and decisions. A common project alone does not establish an order
of work. The model can decline when separate handling makes more sense.

Give related commitments the same `metadata.project_id` through the
commitment API, or include a marker such as `[project:Orchid]` in each
description. For example, “Compare the revised invoice to the order” and
“Confirm the amount before the payment review” can both carry
`{"project_id":"Orchid"}` in their metadata.

The planner uses one project reference per commitment, in this order.

1. An explicit ID or marker. Matching ignores case and repeated spaces.
2. A GitHub repository URL in the description. Issue and pull request
   links resolve to the same organization and repository.
3. Optionally, a literal project name in the description. Configure up
   to 64 distinct names, each 3 to 96 characters, with a comma-separated
   setting such as `COLONYMIND_PROJECT_NAMES=Orchid,Park House`. Use
   distinctive names to avoid grouping unrelated work.

Conflicting references at the same level disqualify that commitment.
The planner uses the existing 256-record window, extends the deadline
horizon to 14 days and considers undated work up to 30 days old. It
skips deliverables, duplicates and items already covered by a duty or an
offer. A nearer individual deadline takes precedence.

One joint review uses a normal discovery slot and covers two to four
distinct commitments. A plan must cite a distinguishing excerpt from every
description. Approval, evidence rechecks, budget, worker capacity and
delivery permissions stay unchanged. A waiting plan lapses when a member
is withdrawn or its project link changes. Turning off project planning
also retires waiting plans. Work already dispatched keeps its receipt.

A joint review has a separate revision digest. An empty review leaves an
individual commitment eligible when it enters the usual 48-hour window.
While a plan is active, other joint plans for that project wait. Completing
or dismissing a plan suppresses new offers for those same members, including
after a switch to classic discovery. Planning never closes the commitments
or sends a message. Check `last_discovery.project_members` for the size
of the latest joint review. Run `python -m pytest tests/test_project_ideas.py`
from the sidecar directory for offline coverage.

An optional `COLONYMIND_PROJECT_ROLE=planning` selects the router's planning role for joint proposals
and their display text repairs. The default keeps the normal deliberation route. Ordinary commitments,
connector work and execution of accepted plans retain their existing routes. The same source, deadline,
authorization and withdrawal checks apply on either route.
