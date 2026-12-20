# Architecture

```
 agent harness ──tool_start / tool_end──┐
                                        ├──► event log ──► kvscope-core ──► report
 vLLM replicas ──KV-cache events───────┘   (mrmw-ring)     (classifier)
                 + requests
```

| Part | Crate or directory | Status |
|---|---|---|
| Shared-memory event log | [`crates/mrmw-ring`](../crates/mrmw-ring) | Done. Lock-free multi-writer ring; checked with Miri, Loom and stress tests on x86 and ARM |
| Event model and classifier | [`crates/kvscope-core`](../crates/kvscope-core) | Done. Trace format, streaming classifier, naive reference, property tests |
| Lean model and proofs | [`proofs/`](../proofs) | Done. Four properties proved; the compiled model agrees with the Rust classifier on random traces |
| vLLM event adapter | `crates/kvscope` | Not yet written |
| Agent harness adapter | `harness/` | Not yet written |
| Command-line tool (record, analyze, report) | `crates/kvscope` | Not yet written |

## Event flow

1. Each vLLM replica publishes KV-cache events: blocks stored, blocks
   removed, cache cleared. The adapter tags each with its replica and a
   timestamp and writes it to the event log.
2. The agent harness writes a `tool_start` when a session begins a tool
   call and a `tool_end` when the call returns.
3. Each prefill request is written with its session, replica and the
   hashes of its prompt's full blocks.
4. The classifier reads the log in order and emits one report per request.

A recorded run is the same events written to a [trace file](trace-format.md),
so analysis can be repeated offline.

## Why a shared-memory ring

The adapters and the classifier run as separate processes on the same
machine. The ring lets every producer append without locks and lets readers
fall behind without blocking anyone: a reader that is lapped learns that
the entry was overwritten instead of reading torn data. See the
[mrmw-ring README](../crates/mrmw-ring/README.md).
