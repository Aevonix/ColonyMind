# Paired capability trials

Enable `COLONYMIND_CAPABILITY_TRIALS=1` on an installation with the local planning role configured. The default is off. The mind must be on, trusted, within its ordinary token budget and receiving fresh body polls. A recent owner turn, queued or dispatched task, ongoing idea generation, consolidation, newly formed work or an ordinary model call takes precedence. A trial is synthetic. It has no tools, personal history, task permissions, message destination or ability to install changes.

## What runs

One background request at a time, at most one new request on a spare mind tick. A proposer sees skill names, the current experimental working method and aggregate prior misses. It proposes a new short text method before seeing any fixtures. The runner then alternates reference and challenger on the same six cases. A second set uses new inputs and reverses call order. A fresh random seed and the case-generator version make the inputs reproducible.

Each free-text comparison uses 25 requests including the proposal. A run may start at most once per day, expires after twelve hours and has a 12,000-token trial budget. Each request reserves 900 tokens on the ordinary initiative ledger, reconciled to actual reported usage on return. A charged overrun disqualifies the run. Off and shutdown cancel the active request. A clean restart between requests resumes at the next pair member. A crash with a request in flight invalidates that run. Missing accounting, a change of model or binding, incomplete rows or a mismatched pair cannot produce a winner.

## What counts

The fixed Python scorer covers dependency scheduling, support from distinct sources, corrected quantities, public versus room-specific knowledge, matching a delivery receipt to its target and selecting a configuration under quality and latency constraints. It rejects duplicate fields and extra output. The audience task distinguishes unauthorized inclusions from omissions and ordering errors.

A challenger must gain at least one correct result in each round, lose no correct result, and pass all disclosure, evidence and delivery cases. An accepted free-text method becomes the reference for future trials only. No production prompt, skill, permission or model weights change. Scores measure this planner on these synthetic decisions. They do not establish general capability, source truth, real message delivery or statistically significant improvement.

## Optional research planning methods

With both `COLONYMIND_PLANNING_METHODS=1` and `COLONYMIND_CAPABILITY_TRIALS=1`, new comparisons use version 2. A running version 1 comparison still completes in isolation. Version 2 asks the planner to combine one to three distinct clauses from `mind/strategy.py`. The model selects only the order and identifiers. Code renders the entire method from fixed local text. Free-form proposals and the original experimental reference never enter this path.

A version 2 comparison adds two paired tool selection cases for 29 requests total under the same 12,000-token budget. The planner must choose a permitted read of an original record for a particular account, ignoring mismatched resources, writes, secondary indexes and unavailable reads. The answer can be no suitable tool. A tool miss in either round disqualifies the challenger. All other paired and critical checks still apply.

Set `COLONYMIND_RESEARCH_ROLE=planning` to make the existing first-pass research route eligible for a winning strategy. On a trusted mind, a passing first comparison schedules confirmation for the next regular slot. The controller reuses the exact method and model binding with a new seed and 28 new calls. No second proposer consumes tokens. A repeated win is required before a canary can start. A failed or interrupted confirmation gives no permission to use the strategy. A change in the incumbent or the clause palette requires a new search. Only its exact tested clauses can guide the tool-free planning call. Other work, including follow-on steps, recurring topics, retries and investigations, retains the original planner. Task authority, worker tool access and effect checks are unchanged.

- One use can be outstanding. The original planning behavior remains available while a task awaits settlement. The controller checks the actual initiative, all steps of a goal, verifier, finding and distinct evidence fields. A saved sequence requiring independent corroboration must have a supported conclusion. Spending all slots without a check can close a provisional goal but cannot earn pilot credit. Two checked outcomes move the method from `canary` to `active`. Each later use requires every prior result still to pass.
- A failed task, missing evidence, owner correction, changed planner binding, invalid model response, interrupted reservation, changed clause definitions or a critical miss on a fresh retest retires the method. The next eligible call returns to baseline. Retiring a method does not cancel work already dispatched.
- Every method expires after 14 days or 12 uses. An active method can be replaced only by a new winner tested against that incumbent with no pending use. A failed field candidate must change before it can immediately compete again on the same model. Turn off either opt-in switch to suspend all live use.
- The next designer sees aggregate skill misses, prior selections and field outcome counts or the withdrawal reason. On an adverse field result, the checked count reflects the uses still supported at retirement. It receives no work descriptions or user records. Read `capability_trials.planning_method` in mind status for phase, use count, checked count, expiry and retirement reason.

An adopted goal carries its trial identity across a restart. Open-ended steps request separate findings and evidence, just like a direct task. The parent accounts for one use. Individual steps receive neither the method nor a new reservation.

A successful confirmation may arrive while the incumbent is still under review. If that same incumbent is active and fully settled by the next regular slot, the challenger can receive one fresh 28-call comparison in that slot. The two prior wins must be adjacent and agree on the tested methods, model and suite. The new comparison must win again. Otherwise the search continues normally. No scheduled critical retest waits for a pending result.

These controls establish a reversible strategy experiment for research planning. Structural receipt checks cannot prove factual correctness or a causal gain on real tasks. The model cannot change code, weights, system settings, authority, or its own scoring rules.

## Review and extension

Read `capability_trials` in mind state for active progress, the latest comparison and any interruption. The local `capability_trials:v1` entry retains the last 30 aggregate reports, most recent paired measurements, reference and proposed method. The output rows contain hashes, timing, counts and labels. The full method texts are excluded from the status response and never sent to the ordinary memory or lesson pipelines.

Add a deterministic generator and exact answer in `trial_cases.py`, update the generator version when fixtures change and test the evaluator separately in `tests/test_capability_trials.py`. Keep scheduling and cost accounting in `trials.py` and paired scoring in `trial_score.py`.

## Transfer to new problem structures

With planning methods enabled, set `COLONYMIND_TRIAL_TRANSFER=1` to test
new candidates on seven familiar skills with different record structures,
rules and exceptions in the second round. The two arms still see matched
tasks. The first campaign uses up to 29 calls and a confirmation uses 28.
The token budget stays the same. Persisted suite and clause identifiers
keep older comparisons separate from new ones.

The next proposal can use the last three screen comparisons for that
baseline. Each contains ordered clause IDs and categorical failures by
skill and arm. No test records, correct answers or second-round scores
enter the designer prompt. If a proposal repeats a recent choice, a
bounded local edit can prioritize a clause related to a recurring miss.
A changed method still has to win both rounds and then confirm on fresh
cases. The usual field checks and expiry continue to apply. Enabling the
option does not promote a method.

See `tests/test_trial_transfer.py` for generator checks, scoring, restart
and feedback isolation. These simulations measure decisions on supplied
records. Evaluate actual research outcomes separately.
