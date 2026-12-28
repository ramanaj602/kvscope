# Architecture

```
 kvscope replay ──pauses / prompts──► harness log ──────────────────┐
                                                                  ├─► kvscope merge ─► trace ─► kvscope analyze ─► report
 vLLM replicas ──ZMQ──► kvscope listen-vllm ──► engine logs ──────┘                    (kvscope-core classifier)
```

| Part | Crate or directory | Status |
|---|---|---|
| Shared-memory event log | [`crates/mrmw-ring`](../crates/mrmw-ring) | Done. Lock-free multi-writer ring; checked with Miri, Loom and stress tests on x86 and ARM |
| Event model and classifier | [`crates/kvscope-core`](../crates/kvscope-core) | Done. Trace format, streaming classifier, naive reference, property tests |
| Lean model and proofs | [`proofs/`](../proofs) | Done. Four properties proved; the compiled model agrees with the Rust classifier on random traces |
| vLLM listener | [`crates/kvscope`](../crates/kvscope) (`listen-vllm`) | Done. Decodes vLLM's ZMQ event stream (both event encodings), fills gaps by replay; run against vLLM 0.35 on L40S and H100 GPUs, and on a two-replica hybrid model |
| Merge and analyze | [`crates/kvscope`](../crates/kvscope) (`merge`, `analyze`) | Done |
| Agent harness | [`crates/kvscope`](../crates/kvscope) (`replay`) | Done. Replays Claude Code (cc-traces) and TraceBench sessions against vLLM's completions API with their real pauses ([how](harness.md)); run against vLLM 0.35 |
| Tier simulator | [`crates/kvscope`](../crates/kvscope) (`simulate`) | Done. Replays a merged run against a CPU-memory or SSD tier under the GPU cache ([how](simulation.md)); a real offload run to check it is planned |

## Event flow

1. Each vLLM replica publishes KV-cache events: blocks stored, blocks
   removed, cache cleared. The adapter tags each with its replica and a
   timestamp and writes it to the event log.
2. The agent harness writes a `tool_start` when a session begins a tool
   call and a `tool_end` when the call returns, and `user_wait_start` and
   `user_wait_end` around a wait on the user.
3. Each prefill request is written with its session, replica and the
   hashes of its prompt's full blocks.
4. The classifier reads the log in order and emits one report per request.

A recorded run is the same events written to a [trace file](trace-format.md),
so analysis can be repeated offline.

In v0.1.0, runs are recorded this way only: each listener writes an engine
log, the harness writes a harness log, and `kvscope merge` combines them
into one trace. Live analysis through the shared-memory ring comes later.
The ring stores fixed-size records, and vLLM's events carry variable-length
block lists, so they need a framing format first.

## Why a shared-memory ring

The adapters and the classifier run as separate processes on the same
machine. The ring lets every producer append without locks and lets readers
fall behind without blocking anyone: a reader that is lapped learns that
the entry was overwritten instead of reading torn data. See the
[mrmw-ring README](../crates/mrmw-ring/README.md).
