# Group guidance and background scheduling

All three features are optional. An unset environment variable preserves the previous behavior.

## Using experience in a shared room

With `COLONYMIND_GROUP_PROCEDURES=1`, the group context assembler can include one general procedure. The current question and an active strategy need matching subjects, and the strategy must also mention the technique. The output is drawn entirely from the reviewed procedures in `mind/transfer.py`. Only strategies with owner or check evidence qualify. Retiring, cooling, erasing or replacing the strategy can remove the match on the next turn. No source excerpt, name, ID, private example, score or source link is emitted. This is a lexical suggestion, and a match can still be irrelevant. Choose an applicable technique using the current question. Add new procedures with a positive and a negative test.

Automatic recall, session search and page reads retain their existing scope. The group key comes from the host. Use a distinct room ID for each distinct audience. In particular, a thread that shares its host's channel ID inherits that channel's knowledge boundary. Never map channels with different readership onto one room.

A host can supply separately authored project summaries in `shared-procedures.json` in the state directory. Here is a fictional entry.

```json
[
  {
    "topic": "ferry",
    "rooms": ["chat:crew", "forum:planning"],
    "text": "The public sailing time is six.",
    "expires": "2027-01-01T00:00:00+00:00"
  }
]
```

This is an explicit release to every member of each named room. Use only text already cleared for that readership. Restrict writes to trusted operators. The file is optional, is read anew for each relevant turn and has no wildcard destinations. The first current entry matching all topic words and the exact room wins. Limit the list to 128 entries and 64 KiB, each brief to 400 printable characters and use zoned timestamps. Removing a row affects future assembly. A message already posted or stored remains available in that room. No tool, outbound action or session grant is created by a brief.

## Giving interactive requests priority

Set `COLONYMIND_TRIAL_METRICS_URL` to the planner's Prometheus endpoint. Each otherwise eligible synthetic request checks the endpoint once before reserving tokens. Unavailable or partial data, running or queued requests, and allocator utilization of at least 90% defer until another tick. The optional check uses a short timeout and never holds a model slot. An idle sample cannot predict the next arrival.

Set `COLONYMIND_BACKGROUND_OVERFLOW=interactive>batch` with two configured family names to prefer a qualified alternate for background hands only. A primary becomes a candidate for relief at 60% pressure or when at least 8,192 tokens of an active prompt remain in prefill. An eligible alternate needs pressure below 40% and no comparable prefill. The optional TensorFold prefill gauge changes only the preference among qualified routes. Missing or ambiguous samples leave pressure as the sole signal. Pressure includes leases and assignments. The override uses the existing route chain, versions, budgets, physical queue readings, and replica tie-breaks. A stale reading cannot attract overflow and no new route is added. Owner jobs keep the ordinary ordering. These are initial thresholds, not a measured throughput claim. Replay representative workloads before tuning them.
