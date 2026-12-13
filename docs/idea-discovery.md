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

With this planning role, `COLONYMIND_PROJECT_BINDING` can name a preferred
binding for joint proposals and copy repairs. Use the exact case-sensitive
binding name from the planning candidates. An unset, unknown or ineligible
name leaves the order unchanged. The remaining candidates keep their order
and the usual fallback policy applies. Verify the selected binding in model
usage for the planning role. Clear the setting to restore the default.

Set `COLONYMIND_PROJECT_SOURCE_ANCHOR=1` to select the first controller
record's full description as the anchor of a verified joint packet. This
avoids asking the model to reproduce a title exactly. The same description
is used for copy repair. Every member must still have a distinct source
citation, and the usual copy, identity and release checks still apply.
Single tasks and connector evidence retain their original anchor checks.
If a preferred planning binding is configured, only its answers receive
the supplied anchor. Fallback planners must still reproduce an exact one.
Both options default to off and can be enabled independently.

Use `COLONYMIND_PROJECT_CONNECTION=1` to ask the extraction role whether all
members need a common decision or depend on each other. This optional
check runs before drafting a plan. It sees the joint descriptions only.
A negative decision skips joint planning while leaving individual work
available. A malformed or missing response takes the existing failed-batch
path. The check charges the normal synthesis budget, cannot grant authority
and does not change release or cancellation checks. It defaults to off.

## One private deliverable after a plan

With incremental discovery and project ownership enabled, set
`COLONYMIND_PROJECT_EXECUTION=1` to let a trusted worker prepare one useful
deliverable from the evidence on a newly issued joint project card. The
default is off. Earlier cards, single commitments, connector offers and
owner-started builds do not enter this path.

The worker may end its plan with a line such as `next_private: checklist S1`
when its result cites S1 and the excerpts suffice to do that work.
The only selections are a checklist, comparison, unsent draft or test plan.
If a decision, new evidence or an outside action is needed, the worker
leaves out this line. No plan prose is interpolated as an instruction.

A later scheduled tick may queue one `project_execution` task. The existing
authority, task capacity, token and time budgets still apply. An exhausted
budget can wait within the original card's deadline. The task has a stable
key per plan. Corrections, changed source revisions, a worker toolset change,
loss of trust, expiry or disabling the feature can invalidate waiting work.
The worker receives only the selected template and the sealed excerpts with
their deadlines. No new messages, commitment closures or external effects
are authorized.

Before accepting a completed task the sidecar rechecks the original sources
and requires a separate bound worker receipt, the requested deliverable
fields and a distinct exact quote for every commitment.
`result_metadata.project_execution.assessment` records the check. The
`supported` outcome verifies these properties only. A faulty analysis can
still cite real evidence. A rejected completion has no artifact on the card.
A supported deliverable stays sealed and is shown through the original
owner card while its sources and ratings remain current. It creates no
further tasks and contributes no artifact text to general recall.

If the sealed store is unavailable or its database is busy when a bound
board result arrives, the report endpoint can return HTTP 503 with code
`project_evidence_unavailable`. Keep the original board receipt eligible
for redelivery. Reconciliation checks the same job, source revisions,
deadline and evidence again. No new worker is needed. Missing references
and unsupported content still fail validation. Recovery requires the board
to retain the original result and the store to recover before expiry.

Run `python -m pytest tests/test_project_execution.py tests/test_project_ideas.py`
from the sidecar directory to exercise the worker, receipt and withdrawal paths.

## Dependent deliverables and review

Enable `COLONYMIND_PROJECT_SEQUENCE=1` alongside project execution to let a
trusted planner request two dependent deliverables on a new project card.
This is off by default. Newly issued eligible cards have up to seven days,
capped by the next commitment deadline. Each worker inherits that same
deadline. Enabling this option leaves earlier plans unchanged.

A temporary vault or database read failure pauses a pending project.
The controller retains its existing slot and original deadline. It must
verify current sources again before displaying, approving or assigning
the work. Expired projects stay unavailable even before the next tick.

A planner can still request a single deliverable or none. If a second
deliverable would build on the first, the planner selects two distinct
templates on one line. For example, an invoice review could produce a
checklist followed by a test plan.

```text
result: Use the registration checks (S1) to test the totals (S2).
next_private: checklist S1 -> test_plan S2
```

Both labels must occur in the result and match the sealed evidence.
Malformed or longer chains start no work. A pair initially has three tasks.

1. Prepare the first deliverable and cite every source.
2. Prepare the dependent deliverable, quoting the specific earlier content
   used and citing every source again.
3. Challenge the pair against the source excerpts. Quote a distinguishing
   claim from each deliverable, explain the judgment and identify a next
   step or decision for the owner.

Each stage has a separate worker receipt. On scheduled ticks the mind can
queue at most one new project task through the existing authority and
budget checks. It reconstructs progress from stored tasks, including
after a restart. It checks prior receipts, content digests, tool scope,
feedback and sources again at each handoff. Earlier reports are untrusted
data. They cannot select more tasks or authorize external actions.

The review records `result_metadata.project_execution.judgment` separately
from the report check. A `consistent` review attaches both deliverables,
the rationale and the next step to the original owner's card. A
`concern` review shows only the concern and the owner decision alongside
the original plan. A failed or blocked step keeps the drafts off the card.
A negative rating or a changed commitment invalidates the handoff. No
automatic message, external edit or commitment closure follows a review.

When a concern requests no repair, both complete expected outcomes
can be enclosed in plain double quotes. Their contents must still match
the corresponding drafts exactly. Source excerpts must still pass all
attribution checks. The original report stays intact. This allowance
applies only to a hold, never to an approval or request for more work.

When a verified board report marks a draft as needing input, the
owner card can identify the draft and source label even if the other
worker has already stopped. The board retains the reason. This cue
does not establish that a fact is missing or authorize a new operation.

The checker validates exact quotations, dependencies and distinct task
receipts. The reviewer may use the same underlying model and evidence as
the workers. An accepted review can still contain an error.

Run `python -m pytest tests/test_project_sequence.py` from the sidecar
directory for synthetic end-to-end coverage.

## Optional project capture and continuation

All three options below default to off. They apply to newly captured
work or new private plans. Installing them does not reclassify a backlog.

* With project ownership and `COLONYMIND_PROJECT_CAPTURE=1`, an explicit
  project heading, recognized project name or repository link in a fresh
  direct owner turn can supply a project ID for matching extracted work.
  The extractor still has to find the work. This step cannot create an
  obligation or grant permission. A matching task under a heading such
  as `[project: Orchid]` can inherit the heading. Distinct explicit IDs
  keep otherwise identical tasks separate. Ambiguity, quoted requests,
  group turns and unsupported descriptions do not supply a link.
  When the extracted task already names the project, the original message
  must independently support both that project and the task wording.
* With project sequences and `COLONYMIND_PROJECT_PARALLEL=1`, independent
  parts can use `next_private: checklist S1 + test_plan S2`. Each part
  needs its own approval and execution slot. Both must finish before the
  review. Continue to use `->` for a dependency. If one part requests
  input, an independent worker already in flight can still submit a
  supported draft. The controller checks the waiting task's board receipt,
  input marker and original plan. The draft stays private. A request for
  input grants no new work or review slot. If the independent part already
  has approval but no board assignment, it retains that approval through
  routine polls. It cannot dispatch until the input request clears.
  Cancellation, expiry or a changed source can still invalidate the work.
* With project sequences and `COLONYMIND_PROJECT_REPAIR=1`, the first
  reviewer may request a single correction while reporting a concern.
  `repair: part 2` targets the challenged field. Only an independent pair
  also allows `repair: part 1`. Two further worker tasks are possible,
  one replacement followed by a new joint review. A consistent review
  must quote a changed fact in the replacement. Another concern ends
  the attempt. No reviewer can rewrite the plan or grant new authority.

If a detail is missing the reviewer can instead request `repair: await S2`,
using the relevant source label. One new private plan can start after
that commitment's description is extended. The original source revisions,
scope, expiry and other commitments still constrain the work. Regenerated
reports and the review must cite the added material. Recovered drafts
carry a warning to verify the facts. Distinct receipts and source excerpts
alone do not establish correctness.

When the ordinary offer catalog fills up, the scheduler checks a separate
window of up to 500 project offers for the same owner. Busy offers take
priority, then unexpired plans in deadline order. A plan can resume even
if unrelated work has pushed it out of the catalog. The scheduler retrieves
the exact first review by its task key and checks the sealed evidence again.
It holds new steps when the active task list exceeds 500. An old proposal
cannot start through this lookup.

Use `tests/test_commitment_project_capture.py`, `tests/test_project_sequence.py`,
`tests/test_project_repair.py` and `tests/test_project_continuity.py` from the
sidecar test suite to exercise restart, rollback, budget, occupancy, backlog
and stale input cases.

In incremental discovery, a newly captured undated commitment with a
project ID and a source turn can wait until ten minutes after creation
for a related item. This gives the joint planner both sources before
an individual suggestion consumes the first action. Eligible pairs can
proceed immediately. The window has no effect on dated items, reminders
from the duty drive, unscoped work or commitments already acted on.
Restarting or editing a commitment leaves its original clock in place.
See `tests/test_project_window.py` for the timing and contention cases.

## Reading a reviewed project in Ideas

Set `COLONYMIND_PROJECT_RESULTS=1` to include recent private project pairs
in the authenticated owner's contract 2 catalog. The default is off. A
catalog entry has a title and summary. Opening it returns both drafts,
the review reason and the owner's next step as fixed items. Each item
comes from the ordinary private packet after the current source,
receipt and joint review checks. These drafts are provisional. A reviewer
can miss a mistake.

List and detail can carry a read-only `project` object. Its opaque
`reference` is stable for the record. The `revision` tracks the verified
evidence and state. Both are lowercase SHA-256 digests. The state is
`needs_input` or `ready_for_review` and `actions` is empty. Discard previously
opened detail when the listing changes revision, changes type or withdraws
the record. A partial page cannot establish withdrawal. Keep older responses
without this object neutral. The card's build status describes preparation of
the card and cannot establish that the underlying project is complete.

The latest six eligible results precede ordinary proposals, within the
existing six-card page size. Selection checks up to eighteen projects
from the last five hundred completed stages and stops at each plan's
deadline. A withdrawn source, a disputed receipt or a review concern
withholds the items. Discovery still sees only passive proposals. Started
private projects are excluded from new feed associations in this mode.
No message, approval, external share or completion of an obligation
is produced by the read. Disabling the option restores the original
rendering, including the underlying owner-only packet on a direct read.
See `tests/test_project_cards.py` for offline API exercises.

The same option includes a read-only **Input needed** entry for a
typed board request when the other independent draft has a distinct
verified receipt. The recent scan includes dispatched and completed
stages within the same limits. The catalog shows no record or board
reference. In owner detail, compare the original commitment with the
request on the private board. The detail identifies the project, the
source label, the blocked kind of work and, for a standard board task,
its ID. Neither worker report nor the worker’s explanation appears.

If you can confirm the missing fact, add it to the task as a comment
and unblock it on the board. A comment informs the worker. Check the
later drafts against it yourself. Reading a card cannot unblock a task,
submit a reply or authorize new work. Resolution, a disputed receipt,
loss of the underlying evidence or expiry withdraws the guidance.
See `tests/test_project_wait_card.py`.
