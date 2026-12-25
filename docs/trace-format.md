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
| `user_wait_start` | `t_us`, `session` | `session` finished its turn and is waiting on its user |
| `user_wait_end` | `t_us`, `session` | The user's next message for `session` arrived |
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
| `NestedPause` | `tool_start` or `user_wait_start` for a session already in a pause of either kind |
| `UnmatchedPauseEnd` | `tool_end` or `user_wait_end` for a session not in that kind of pause |
| `BadRequestShape` | `block_size` is 0, or `tail_tokens` is not less than `block_size` |

Engine events are lenient on purpose, because engines can report a block
twice: storing a block a replica already holds, or removing one it doesn't,
is a no-op.

## Engine logs and harness logs

A trace is usually assembled by `kvscope merge` from two kinds of input,
both JSON Lines.

### Engine logs

Written by `kvscope listen-vllm`, one per replica. Each record is a trace
event (`block_stored`, `block_removed`, `all_blocks_cleared`). Stores also
carry the fields merge needs to match prompts to blocks:

| Field | Meaning |
|---|---|
| `parent` | Hash of the block before the first stored block, or `null` at the start of a prompt |
| `token_ids` | Token ids of all the stored blocks, concatenated |
| `block_size` | Tokens per block |

Trace readers ignore these extra fields, so an engine log is also a valid
trace of engine events.

Block hashes are 64-bit: the low 8 bytes of vLLM's hash, read big-endian.
This is what vLLM itself publishes when it is set to integer hashes, so the
same block has the same id whichever mode vLLM uses, and on every replica.

### Harness logs

Written by the agent harness. They hold `tool_start`, `tool_end`,
`user_wait_start` and `user_wait_end` events
as in a trace, and `prompt` records in place of requests:

```json
{"kind":"prompt","t_us":3000000,"session":7,"replica":0,"token_ids":[101,2023,2003]}
```

| Field | Meaning |
|---|---|
| `session`, `replica` | As in a trace |
| `token_ids` | The whole prompt, tokenized with the model's tokenizer |
| `block_size` | Optional. If absent, merge uses the replica's block size from its stores, then `--block-size` |
| `synth` | In place of `token_ids`: the recipe `kvscope replay` built the prompt from (`seed`, `blocks`, `block_tokens`, `token_lo`, `token_hi`, and for a prompt that ends mid-block, `tail` and `tail_key`). Merge rebuilds the tokens from it; see [the harness](harness.md#prompts) |

`kvscope replay` also writes two records that `merge` reads and leaves out
of the trace: `replay_meta`, first, with the settings the replay ran with
(pause scale, gap cap, user-wait cutoff, concurrency, model), and a
`response` after each request:

```json
{"kind":"response","t_us":3412000,"session":1048576,"replica":0,"sent_us":3000000,"ok":true,"ttft_us":180000,"latency_us":412000,"prompt_tokens":128,"output_tokens":5,"error":null}
```

A failed request has `"ok":false` and, in `error`, the reason, such as
`timed out after 1800 s (--request-timeout)`. `merge` counts them as
`failed_requests`: their prompts stay in the trace, but vLLM may have
computed only part of them.

Pause records from `kvscope replay` can carry two more fields. A pause it
labelled from a main-agent gap alone has `"main":true` and `gap_us`, the
recorded gap in microseconds. `merge --user-wait-after SECS` labels those
pauses again: a user wait if `gap_us` is at least the cutoff, a tool call
otherwise. Other pauses pass through as written.

**Timestamp a prompt when the request is sent.** Merge orders records by
`t_us`, and a request is classified against the cache as it was at that
moment. vLLM publishes `block_stored` for a prompt's blocks while it
computes them, so a prompt stamped at completion would be classified after
its own blocks were stored, and would count them as hits. (Found by Kevin
Zimmerman's first two-replica run: a cold warm-up prefill came out as a
2,880-token hit, while vLLM itself reported 0% prefix-cache hits.)

Pause events follow the same rule, on the same clock as the engine logs:
`tool_start` when the agent hands off to the tool, `tool_end` when the
result is back; `user_wait_start` when the agent's turn ends and it hands
control back to its user, `user_wait_end` when the user's next message
arrives (before that message's prompt).

Merge turns each prompt into a `request`. Block `i` of the prompt is the
stored block whose parent is block `i - 1` and whose tokens match. A block
never stored gets a fresh id, and so does every block after it.
