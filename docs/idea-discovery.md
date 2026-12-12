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
