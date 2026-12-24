# Architecture and ownership

Status: current ownership decisions and remaining implementation work. Built-artifact
qualifications cover the native attachment, canonical source memory and shared
work. Individual deployments still need to verify their active loops. Current
defaults and remaining limitations are documented in the README and the linked
capability guides.

Phase 1 establishes the first supported ColonyMind baseline. Support targets the
current installation on stock Hermes (1.1.1, 1.1.0 or 0.21.3 through 0.23.x). Older
ColonyMind releases, aliases and database layouts carry no public compatibility
promise. Retained implementation paths still need their current consumers and
data accounted for before removal; this document does not claim they are gone.

ColonyMind supplies persistent cognition to a host runtime. A private deployment
supplies one agent's identity, integrations and operating environment. Build on
the existing implementation by giving each kind of state and work one owner.
Move working callers onto that boundary before retiring their predecessors.

## Responsibilities

| Owner | Responsibility |
| --- | --- |
| Host runtime | Channels, interactive tool loop, working transcripts, native delegation, user-facing schedules and runtime-specific lifecycle. |
| ColonyMind | Durable experience, knowledge, identity-state representation, relationships, commitments, work coordination, authority, consent and evaluated learning. |
| Private agent | Its constitution, preferences, opinions, contacts, credentials, retained data, model policy, deployment bindings and custom integrations. |
| Model endpoints | Interchangeable inference for named functions. A model's hidden state or embedding space is not authoritative agent memory. |
| Integration adapters | Translate a particular transport, application or device into scoped turns, observations, operations and outcomes. |

Identity mechanisms belong in ColonyMind; a particular identity belongs to its
private instance. Multiple interfaces may explicitly share that instance.
Different deployments must not be merged by discovering their configuration
directories on the same host.

Hardware-specific software remains in the deployment even when its code could
theoretically be reused. Phone bridges, camera ownership, room audio, firmware,
device provisioning and fleet inventories are not prerequisites for ColonyMind.
Extract an optional public integration only when another deployment establishes
a real need for it.

## A small core

Organize the existing Python code around four domains:

1. Identity and authority: principals, assurance, grants, corrections and
   relationships. Familiarity can affect communication; it cannot grant access.
2. Evidence and memory: source records, beliefs, opinions, procedures, retrieval,
   contradiction handling and erasure.
3. Work and commitments: accepted intentions, proposals, consent, execution,
   leases, cancellation, receipts and uncertain outcomes.
4. Learning and evaluation: observed failures, hypotheses, candidate changes,
   held-out evaluation, promotion and regression detection.

These are module boundaries, not four services. Model calls must not hold
database transactions. Privileged workers, real-time media and the deterministic
recovery supervisor remain separate processes because their failure modes and
access differ. Add other process boundaries only for measured operational needs.

Use one implementation for each responsibility. Do not create empty facades,
a service per cognitive faculty or another scheduler for tasks the host already
executes. Retire unused paths and aliases. Where current callers or retained
state still depend on a predecessor, resolve those dependencies before deleting
it; historical compatibility alone is not a reason to keep it.

## Learning in weights

Authority and truth live outside model weights. Small learners may compile habits and salience from the record,
inside the [plasticity contract](PLASTICITY.md), and those learned artifacts can be rebuilt or dropped. Text lessons
and evaluated weight learning coexist. The core supports versioned learned revisions, re-rendered training rows and
automatic gates; no gate waits for a separate approval or observation period before a passing revision serves.

| May change inside its declared gates | Remains outside learned control |
| --- | --- |
| A configured learner's weights, ranking, routing, filtering and predictions | Facts, provenance, identity, consent, authority, safety floors and the protected set |
| Discretionary timing inside its declared bounds | Owed work, requested work, deadlines, safety alerts and approval requirements |

Every served revision traces through its retained periods to record references. Training re-renders only sealed,
screened records; adversarial content cannot label itself, and safety points learn tighten-only from live data.
A revision serves only audiences allowed to see its training data, with the base for other requesters. Private
adaptations are never folded into a shared base. The authority, guard, floor, secrets and session map remain
independent of plasticity; identity models and protected evaluation items are excluded from learning.

A passing revision serves with the previous revision scored on the same inputs and automatic rollback on measured
regression. A failed gate keeps the previous revision serving. Erasure unserves contaminated closures first, removes
their training artifacts and rebuilds cleanly or discards the affected periods, across dependent learners as well.
It cannot undo an action already taken. Every learner reports its evidence, comparison and revision changes.

Learners run locally with the deployment's resource guards and budgets. Validation runs on isolated copies, and the
serving path does not depend on a separate validation host. Learned health predictions warn; deterministic guards
retain control of protective actions. The host runtime and its core need no modification for weight learning.

## Integration contract

The following are responsibilities for the shared client/API contract, not new
endpoints already implemented by this change. Evolve the existing schemas and
adapters rather than installing a parallel protocol.

| Operation | Input and result |
| --- | --- |
| Prepare a turn | Trusted caller scope, conversation/turn identifiers, audience, utterance, attachment references and deadline produce authorized context, state revisions and source handles. |
| Record experience | Idempotent source/event identifiers, occurrence time, provenance, scope and content/media references receive a durable acceptance acknowledgement. |
| Commit an intention | Task, targets, resource preconditions and applicable authority produce an accepted commitment, a conflict or a decision proposal. |
| Execute and reconcile | A scoped worker claims admitted work and reports observed completion, failure, cancellation or uncertainty with effect receipts. |
| Inspect or forget | Authorized queries expose accepted state; forgetting appends a curated tombstone and receipt, fences recalled source evidence and dependencies, and retains historical data. |

An adapter's fields cannot assert arbitrary human identity or privileges. Its
registered authority constrains the principals, sources and operations it may
represent. A device credential proves the device, not its speaker.

Use existing tool descriptions, including MCP where appropriate, for operation
names, schemas and targets. Capability declarations describe what an adapter can
do; grants determine what it may do. ColonyMind can remember a resource and its
observations without owning the resource's firmware, room registry or media
transport. Namespaced metadata and stable resource references are sufficient.

Adapters own local buffering and retries. Acknowledging local capture is
different from acknowledging central acceptance. Effects outside the database
need endpoint idempotency where available and reconciliation where the result is
uncertain; a queue alone cannot guarantee exactly-once physical effects.

## Hermes boundary

Keep one integration distribution with the native general-plugin and exclusive
memory-provider registrations. Share their client and durable ingestion code,
with explicit callback ownership so a turn is recorded once.

Use the memory provider for automatic per-turn recollection, native hooks for
lifecycle, middleware for execution checks, and the general plugin's registered
tools for explicit calls. Retain
native compression after a supported durable checkpoint. Do not insert memory
globally through a model proxy or replace the host tool loop.

Another host's agent reads through the MCP endpoint, bound to a credential of
its own and read-first ([MCP](MCP.md)): its tools read what that credential may
read, and its one write, a note, is kept under the credential's own identity.
It is not a second body: nothing there answers an ask, changes a grant or
erases, and the Hermes adapter does not use it.

Delegate native scheduling and subagent execution to Hermes. Pass scoped task
context to children and ingest their outcomes into the same work state. A
rewound conversation does not rewind a real-world commitment or completed
effect.

Attachment selects an exact runtime and profile. Configuration staging,
activation and observed behavioral readiness are different states. A copied
plugin or successful health request does not prove the integration is active.
Every host interface the adapter uses is a stock Hermes seam: the plugin
hooks, the memory-provider entry point, the kanban store, the worker profile
and the configuration keys `colonymind init` writes. No patch is applied and
no separate runtime is prepared; `colonymind doctor` checks the supported
release range. Existing source, profiles and service commands are not silently
replaced.

Keep cognition and deployment identity outside Hermes. Limit the
delta to generic interfaces and required correctness repairs, preserve upstream
attribution, and qualify the built package against official source on each update.
CI runs installed-adapter behavior and the affected native regressions. Remove a
patch when official behavior makes it unnecessary. Upstream acceptance can reduce
maintenance, but is not a release gate or another approval process.

`colonymind init` selects one home, preserves unrelated configuration and
uses the native general-plugin and memory-provider registrations. It installs
the sidecar user service through systemd or launchd. Existing gateways are not
restarted by attachment. See the [install guide](INSTALL.md) for activation
and [the native adapter](HERMES-ADAPTER.md) for the evaluated learning path.

## State ownership and recovery

Keep SQLite as the canonical store for the supported local deployment. The
canonical source ledger, claims and projection outbox share its transaction
boundary. Other existing domains still own separate databases; a backup of
several databases is not one atomic snapshot. Local adapters also use SQLite
for durable delivery outboxes.

Contacts, verified handles and owner corrections belong to the contact database.
Nothing outside it creates, prunes or mirrors contacts.

Lance is an optional, replaceable semantic index. A deployment can start with
lexical source recall and add embeddings later. Original image bytes retain
content hashes and source-ledger ownership independently of generated captions.
There is no graph database: the optional Neo4j graph, the SQLite world model and
the belief engine were removed in M8, replaced by the source claims and the mind's
nightly consolidation. Records that lived only in the graph had no canonical
provenance and are not reconstructed; `colonymind upgrade` moves the retired local
state files (`colonymind-beliefs.db`, `colonymind_world_model.db`, the chain's
identity files) into the upgrade backup.

Do not make PostgreSQL a prerequisite or migrate databases to obtain a more
impressive architecture. Revisit it when measured write contention, operations
across machines or a specific cross-domain invariant requires a different
transaction boundary. Compare that change with consolidating the affected
SQLite tables first. A future migration must preserve identifiers, evidence,
corrections, consumed consent, revocations, tombstones and uncertain effects.
Never perform best-effort dual writes or reconstruct historical authority with
a model.

Commit an accepted state change, its event and its delivery/index outbox in one
transaction. Search returns candidate identifiers; current authoritative scope,
revision and deletion checks run before private content reaches a model.
Recent unindexed records remain recallable. Index generations record an
immutable embedding model revision or digest, dimensions, preprocessing and
modality. Never mix incompatible generations even when role names, model names
and dimensions match.

The source-memory backup captures consistent individual SQLite databases and
the original images owned by their captured ledger. Restore verifies their
bytes before writing. [Recovery coverage](SOURCE-MEMORY-RECOVERY.md) describes
what remains outside that backup, including host transcripts.

Before returning restored state to service, recovery must establish an acknowledged authority/erasure watermark from a
surviving source. A stale backup cannot certify itself. If current authority
cannot be established, hold consequential work and quarantine restored private
recall. Roll back compatible code against current state instead of rewinding
grants and effect receipts.

## Consent without blocking unrelated work

Keep proposals, consent and execution distinct. A proposal holds neither an
execution lease nor a global drain lock. Finish a candidate's authorized build,
tests and recovery preparation before requesting a concrete decision.

The same durable decision is accessible through authenticated interfaces.
Notifications are optional transports. Their delay or expiry cannot imply
approval, erase work or block unrelated tasks. Bind consent to the actual
effect, artifact, target, constraints and recovery plan. A still-valid grant
can issue fresh worker credentials without another owner decision.

Revalidate before dispatch, lock only conflicting resources, execute the
approved work and verification, and reconcile the result. Preserve independently
checked trust boundaries and existing digest conventions while removing
duplicated orchestration. Simplification is not permission to make an old
approval reusable.

## How to extend and verify it

A new integration should need an adapter and configuration, not edits across
memory, identity, routing and permission engines. Prove this with an independent
test adapter before designing a universal device framework.

Every feature names the observable behavior it serves and its sole execution
owner. Its completion evidence includes the actual trigger, accepted state,
far-end result and recovery behavior. Tests should exercise lost acknowledgements,
duplicate delivery, conflicting sessions, stale recall, revocation and restart
where relevant. Keep status honest: staged, active, degraded and unverified are
different outcomes.

The integrated demonstration is a fact recalled in a new session, one shared
commitment observed through another interface, and a decision that can wait
while independent work continues. Source-backed images, inspectable self-state
and native skill evaluation extend those contracts. Their availability in a
package does not establish that a deployment has enabled or qualified them.

## Memory operations

Automatic context, explicit `/v1/host/memory/search` and `/v1/host/memory/read` use scoped canonical sources. Search returns a selected evidence packet, its item count and source revisions. It does not return graph strength, global memory counts or an unscoped list of private conflicts. Source annotations carry corrections; they do not mark a claim as true merely because an operator clicked verify.

A complete recalled assistant quotation can travel with its exact user input, either from the same attributed turn or a recorded input reference. Each speaker retains separate text, message identity, source revision and reported/recorded times. This is conversational context: a question remains a question, and an acknowledgment does not independently verify the input. The pair uses the same relevance pass and total context budget as other evidence; an oversized pair offers source references without half of the conversation. Structured assertions, media and tool results keep their own representations. A supplied memory or tool-result dependency alone does not nominate its original content for injection. This representation is covered by scoped correction, erasure and selection tests; improved processor answers still require behavioral measurement.

Hermes owns conversation compression and its durable memory-provider checkpoint. The sidecar has no parallel adaptive-compression package. Graph-only memory statistics, manual verification, conflict lists, distillation previews and the manual vector-vacuum route are removed, and M8 removed the graph memory itself with its pruning and maintenance. The research, synthesis and cognition components that only read the graph are gone.
