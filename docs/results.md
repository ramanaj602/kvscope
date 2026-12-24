# Results

> **Not yet written.** Measurements are planned for December 27–28, 2026.

## What will be measured

- Real coding-agent sessions replayed against vLLM with prefix caching on,
  at 4, 12 and 20 concurrent agents, from two public workloads
  ([why two](harness.md)): SemiAnalysis's cc-traces, for user waits and
  subagents, and TraceBench, where every gap is a tool call and prefixes
  are shared across sessions.
- On cc-traces, how many real tool calls the user-wait cutoff mislabels,
  measured on TraceBench's labelled tool calls: 8.4% at 30 s, 4.7% at 60 s,
  2.4% at 120 s.
- For each run: hit tokens, and computed tokens by cause (`cold`,
  `wrong_replica`, `tool_pause`, `user_wait`, `capacity`).
- The pause lengths of the replayed workload, within turns and across
  turns, compared with the published measurements in
  [classification](classification.md#why-user_wait-exists).
- Alongside: time to first token and total time per request, from the
  replay's own `response` records, and throughput.

## Real time against compressed time

Some agentic benchmarks divide recorded pauses to keep clients busy;
TraceBench divides them by 50 ([Particle](https://particle.ai/blog/tracebench-agentic)).
If evictions during pauses are a large share of recompute, compressing time
should hide most of them, and a benchmark built that way would reward
changes that don't help real agents.

The planned comparison: the same traces, the same concurrency and the same
engine settings, replayed with `--pause-scale 1` and `--pause-scale 0.02`,
reporting the cause breakdown and time to first token of each. The result is
published whichever way it comes out.

## The go/no-go gate

The work after kvscope (keeping paused sessions' cache, prefetching it back
from SSD) only pays off if tool pauses cause a meaningful share of the
waste. The gate: if `tool_pause` is **less than 15%** of computed tokens,
on both workloads,
that line of work stops, and these results are published as they are.
`user_wait` is reported alongside, since it points to a different fix.

## SSD tier simulation

> **Not yet written.** Planned for December 29, 2026: replaying recorded
> traces against a simulated SSD tier, comparing no tier, LRU eviction, and
> eviction that protects paused sessions.
