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

## Reviewing prior work

The goal stores an at-closure review inside `result_metadata.research_review`. It lists the step IDs accepted in order, the subset with sources and the subset reporting a gap. The progress note points to the latest accepted report. The count of reported gaps is historical, including gaps a later step may have resolved. Findings remain on their own rows and are available to owner-scoped recall without copying the claims onto the parent.

For the current review, call `Goals.render(goal)`. It recomputes the valid prefix using current ratings, including owner corrections since closure. The underlying settlement and its historical review remain intact. There is no migration, additional scheduling loop or time-based scan.

The implementation is in `sidecar/colonymind/mind/research_plan.py` and `research_review.py`. Run `python -m pytest tests/test_mind_research_plan.py tests/test_mind_research_review.py` from `sidecar` to exercise the worker, correction, restart and closure paths.
