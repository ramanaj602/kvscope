# Results

> **Not yet written.** Measurements are planned for December 27–28, 2026.

## What will be measured

- Real coding-agent sessions replayed against vLLM with prefix caching on,
  at 4, 12 and 20 concurrent agents.
- For each run: hit tokens, and computed tokens by cause (`cold`,
  `wrong_replica`, `tool_pause`, `user_wait`, `capacity`).
- The pause lengths of the replayed workload, within turns and across
  turns, compared with the published measurements in
  [classification](classification.md#why-user_wait-exists).
- Alongside: time to first token on resumed turns versus new sessions, and
  throughput, from the engine's own metrics.

## The go/no-go gate

The work after kvscope (keeping paused sessions' cache, prefetching it back
from SSD) only pays off if tool pauses cause a meaningful share of the
waste. The gate: if `tool_pause` is **less than 15%** of computed tokens,
that line of work stops, and these results are published as they are.
`user_wait` is reported alongside, since it points to a different fix.

## SSD tier simulation

> **Not yet written.** Planned for December 29, 2026: replaying recorded
> traces against a simulated SSD tier, comparing no tier, LRU eviction, and
> eviction that protects paused sessions.
