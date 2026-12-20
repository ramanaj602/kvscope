# Trace format

A trace is a text file with one JSON object per line (JSON Lines), in time
order. Blank lines are ignored. Parsing and writing are in
[`event.rs`](../crates/kvscope-core/src/event.rs).

```json
{"kind":"tool_start","t_us":1000,"session":7}
{"kind":"block_removed","t_us":1500,"replica":0,"blocks":[42]}
{"kind":"tool_end","t_us":2000,"session":7}
{"kind":"request","t_us":2100,"session":7,"replica":0,"blocks":[42,43],"block_size":16,"tail_tokens":5}
```

## Common fields

| Field | Type | Meaning |
|---|---|---|
| `kind` | string | The event kind, below |
| `t_us` | unsigned 64-bit | Microseconds on one clock shared by all adapters |
| `replica` | unsigned 32-bit | Engine replica (one inference server instance) |
| `session` | unsigned 64-bit | Agent session (one conversation) |
| `blocks` | array of unsigned 64-bit | Block hashes |

## Event kinds

| `kind` | Fields | Meaning |
|---|---|---|
| `block_stored` | `t_us`, `replica`, `blocks` | The engine cached these blocks on `replica` |
| `block_removed` | `t_us`, `replica`, `blocks` | The engine evicted these blocks from `replica` |
| `all_blocks_cleared` | `t_us`, `replica` | The engine dropped its whole prefix cache on `replica` |
| `tool_start` | `t_us`, `session` | `session` started waiting on a tool call |
| `tool_end` | `t_us`, `session` | `session`'s tool call returned |
| `request` | `t_us`, `session`, `replica`, `blocks`, `block_size`, `tail_tokens` (default 0) | A prefill: the prompt's full-block hashes in order, and the partial last block's token count |

## Ordering

Events must be in non-decreasing `t_us` order. Events with equal times are
applied in file order, and that order decides whether an eviction fell
inside a tool call.

## Invalid traces

The classifier stops at the first invalid event and leaves its state
unchanged.

| Error | Cause |
|---|---|
| `Parse` | A line isn't valid JSON for an event (reported with its line number) |
| `OutOfOrder` | An event's time is earlier than the one before it |
| `NestedToolStart` | `tool_start` for a session already in a tool call |
| `UnmatchedToolEnd` | `tool_end` for a session not in a tool call |
| `BadRequestShape` | `block_size` is 0, or `tail_tokens` is not less than `block_size` |

Engine events are lenient on purpose, because engines can report a block
twice: storing a block a replica already holds, or removing one it doesn't,
is a no-op.
