# Private conversation handoff

A private conversation can pick up a reference made in another direct session. The host projects a small set of attributed quotes from the existing source ledger during context assembly. It stores no second transcript, issues no inference and gives the receiving channel no new authority.

## Enablement

Set `COLONYMIND_CONVERSATION_HANDOFF=on` in the sidecar and matching memory provider. Both default to off. Verify each channel's existing grants first. Deploy the matching provider and capture plugin before switching the sidecar. Disable the switch on both to return to the earlier owner continuity policy. The lightweight temporal endpoint omits its old summary while the switch is on.

* The host must authenticate a resolved owner in a private direct conversation, with a corresponding channel and sender. The normal direct answer envelope identifies eligible exchanges. A trusted adapter without an answer envelope may attest a specific input using `context.metadata.direct_conversation=true`. Derive this from the authenticated transport. Never accept it from a message or a model.
* The first canonical write decides eligibility. Existing history stays unmarked. This adds two partial indexes on the existing source channel table. No transcript migration or replay is needed.
* Context assembly requires the private owner, a real query, a session and a channel. Set `context.metadata.conversation_handoff=true` alongside the normal private verdict or the direct attestation. No group, background task or shared viewer should request it. The host excludes those contexts. Keep all original audience checks on the consuming adapter.
* The returned owner continuity section carries exact source revisions. Bind them to the current answer before revealing quotes. The bundled provider withholds the section if native capture declines. Other adapters must preserve the same dependency through their delivery and erasure paths.

## Limits and interpretation

The reader looks back 72 hours outside the current session. It reserves a recent candidate per recognized platform and then fills remaining space by recency. It checks at most twelve candidates and returns up to six in chronological order, bounded to 2,048 characters. Long messages may be abbreviated or omitted. Corrected, withdrawn and ineligible records can leave fewer results. Sensitive-text filtering is best effort. Keep credential handling outside conversation capture.

The read overlaps other context producers. An additional wait of up to 60 ms is allowed. On an unavailable read the conversation can continue without the section. A quote is a recollection. Check facts and outstanding work against the authoritative source before relying on a conclusion or repeating an action.

Run `sidecar/tests/test_conversation_handoff.py` together with the owner continuity and memory provider tests. These use synthetic people and private channels.
