# Research sequences and evidence review

A multi-run curiosity goal can use its existing task budget to investigate a question over multiple ticks. The planner supplies an ordered list. Each step receives an ordinary task and its own authority decision. The final worker is asked for a conclusion, contrary evidence and remaining uncertainty. No additional model or approval is needed to run the structural review.

A worker can report separate lines or equivalent JSON fields.

```text
finding: The registry recorded the transfer on 17 May 1913.
evidence: Register 14, leaf 8, entry 12
gap: Check when the deed was signed.
```

The report is attributed to the worker. The check establishes structure and progress. It cannot verify a factual assertion, establish that a source exists, detect a paraphrased duplicate or resolve a contradiction. The next worker is asked to check the sources, identify disagreement and address reported gaps within its own assignment.

## How the sequence advances

- Each step's `result_metadata.research_review` distinguishes a source supplied by the worker from a report with no separately labelled source. Older inline findings remain usable. The handoff flags any missing source for independent checking.
- A placeholder, explicitly missing support, or the claim repeated as its own support fails the check. Repeating an earlier finding requires a distinct source. A different finding can reuse an earlier source.
- A correction or missing prerequisite breaks the chain. A negative rating after dispatch blocks the dependent report from advancing the sequence. Rejected reports remain on their audit rows. The check adds no automatic retry or new grant.
- A handoff quotes at most six earlier steps. A longer chain keeps the first and latest five. Each source, finding and gap is bounded. Only the original task rows determine eligibility.
- A sequence's own structural result cannot promote a lesson or reverse a judgment against an approach. Explicit owner verification may still do so.

## Independent checks on new plans

Set `COLONYMIND_RESEARCH_REPLICATION=1` to reserve one ordinary task for a second investigation of a specific question. The default is off. Enabling the option requires evidence for **every** step in newly adopted multi-run research sequences. The saved plan retains that requirement across restarts and configuration changes. Existing plans and single tasks keep their original rules.

With a goal budget of three tasks, the planner can propose two steps and specify the question in `goal.description`. The first worker gathers evidence. The second proposes a short answer. A separate task then investigates the same question. Its brief omits prior findings, references to earlier steps, source hints, strategy notes, opinions and lessons. Each task still needs its own ordinary authorization and consumes a goal slot. If the proposal fills every slot, the goal can finish as `provisional` without a check. No extra task is created outside the budget.

For the question “When did the registry record transfer of parcel 47?” the final two reports might read as follows.

```text
finding: 1913-05-17
evidence: https://deeds.example/files/47 | Volume 3, page 79
gap: none
```

```text
finding: 1913-05-17
evidence: Index 14 | Leaf 8, parcel 47
gap: none
```

The sidecar compares the reports itself. A worker's own verdict has no weight. The independent run needs a distinct task receipt and a source identifier with a locator or reproducible observation. Another path on the same web host and another page in the same identified record count as the same source. The check also compares the new identifier against identifiable earlier collection sources. Use a stable identifier before `|` and put the page or location after it.

When citing several records, use a separate `evidence` line for each record or a JSON array. Commas can be part of a title or locator. The first four entries can support a finding. Any later entries can only rule out a duplicate in a later check. A verifier can cite an earlier source alongside a new source with a locator. A second citation of the old source alone cannot corroborate the answer. The check treats `Deed #47` and `Deed 47` as the same record. Distinct identifiers do not guarantee independent authorship or data.

A revised finding needs its own citations. A correction to the active goal or an earlier step can invalidate a dependent check after approval, after dispatch or after closure. A completed goal retains its original closure record for audit. Its current review and any trial credit depend on the evidence that remains eligible. Expiry of a follow-up window alone does not revoke a valid result.

| Current review | Meaning |
| --- | --- |
| `pending` | The check is still outstanding. |
| `provisional` | The plan used the available slots without a check. |
| `corroborated` | The two short answers agree, with different reported sources and no outstanding gap in either answer. |
| `conflict` | The supported answers differ. |
| `same_run` or `same_source` | The task receipt or reported source failed the independence check. |
| `unresolved` | The evidence is incomplete or an answer remains uncertain. |
| `invalidated` | A correction or missing prerequisite broke the chain. |

Answer comparison ignores basic presentation differences and retains numeric signs, decimals and case distinctions in quantities such as `1 MW` and `1 mW`. Equivalent paraphrases can disagree under this conservative comparison. Both workers can use the same model. The sidecar does not fetch or authenticate their sources, check whether publishers share an upstream source or establish factual truth.

For these plans, intermediate claims stay on the task rows. A corroborated result adds an owner-scoped memory pointing to both reports. Only the original checked answer becomes eligible for outreach. A later correction to either task prevents a pending answer from being offered. No report automatically becomes a lesson. A failed comparison ends this sequence without counting as a worker failure for the circuit breaker.

## Reviewing prior work

The goal stores an at-closure review inside `result_metadata.research_review`. It lists the step IDs accepted in order, the subset with sources and the subset reporting a gap. The progress note points to the latest accepted report. The count of reported gaps is historical, including gaps a later step may have resolved. Findings remain on their own rows. With independent checks disabled, accepted findings also appear in owner-scoped recall.

For the current review, call `Goals.render(goal)`. It recomputes the valid prefix using current ratings, including owner corrections since closure. The underlying settlement and its historical review remain intact. There is no migration, additional scheduling loop or time-based scan.

The implementation is in `sidecar/colonymind/mind/research_plan.py`, `research_review.py` and `research_replication.py`. Run `python -m pytest tests/test_mind_research*.py tests/test_research_outreach.py` from `sidecar` to exercise worker dispatch, correction, restart and closure.

## Repeated research citations

A report can cite a stable research identifier or a supported resolver URL. The comparison also recognizes common DOI, arXiv, PubMed and PubMed Central references, including publisher DOI paths and the arXiv DOI form. Several versions of one preprint count once. ASCII case differences in a DOI do not create a new record. Use a complete identifier with the location after the vertical bar. An earlier collection note can exclude an identifier even if a page reference follows it in prose.

The ordinary web host exclusion still applies. Two links through one resolver cannot independently corroborate a claim, even if the records differ. Distinct explicit identifiers and a separate located source still qualify. These checks use only the identifiers in the reports. They cannot prove that a record exists, link all publication versions, map a PubMed ID to its article DOI, or show that two papers use different data. No source is fetched. A check against an older achievement can withdraw support if its sources now resolve to the same record.

## Inconsistent research outlines

With independent research checks enabled, a proposed curiosity goal with an explicit multi-step outline must pass the ordinary outline checks. A completion count below the number of planned runs can be raised to match a valid outline. The usual task limit and independent-check reservation still apply. An outline with no slot for replication stays provisional.

For other rejected outlines, the current planning attempt counts against the ordinary thought budget. The next eligible attempt gets a short revision note. No worker is dispatched from that rejection and the rejected planning method earns no credit. A goal without a proposed sequence still follows the ordinary open-ended path.
