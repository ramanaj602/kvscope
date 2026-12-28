# How tokens are classified

For each prefill request, kvscope splits the prompt's tokens into **hits**
(served from the cache of the replica handling the request) and **computed**
tokens, and gives every computed token exactly one cause.

The rules below are implemented in
[`kvscope-core`](../crates/kvscope-core/src/classify.rs), restated naively
in [`reference.rs`](../crates/kvscope-core/src/reference.rs), and checked
against each other on thousands of random traces.

## Blocks

Engines cache prompts in fixed-size *blocks* (for example 16 tokens), each
identified by a hash of its contents and everything before it. A request
lists the hashes of its prompt's full blocks in order, plus the number of
tokens in a partial last block (its *tail*). Engines never cache a partial
block.

## The rules

For a request from session `S` on replica `R`:

1. **Hits.** Walk the request's blocks from the start. Every block cached on
   `R` is a hit, up to the first one that isn't. Engines only reuse a
   *contiguous* cached prefix.
2. **Each block after that is computed.** Its cause is the first of these
   that applies:
   1. `cold`: the block was never stored on any replica.
   2. `wrong_replica`: the block is cached right now, on some replica other
      than `R`.
   3. `tool_pause`: the block is cached nowhere, and its most recent
      eviction happened while `S` was in a tool call.
   4. `user_wait`: the block is cached nowhere, and its most recent
      eviction happened while `S` was waiting on its user. (Added after
      research on public agent traces; see [below](#why-user_wait-exists).)
   5. `capacity`: anything else (evicted outside `S`'s pauses, or by a
      cache reset). A trace from `kvscope merge` places each request where
      the engine admitted it, so this includes blocks evicted while the
      request waited in the engine's queue, which under load is most of it.
3. **After the first miss, cached blocks inherit its cause.** A block still
   cached on `R` but after a miss can't be reused, so it takes the cause of
   the first missed block.
4. **The tail is `cold`.** Its tokens are new content the engine never
   cached. Reports also show the tail on its own (`tail_tokens`), since it
   is computed on every request regardless of the cache.

### What counts as "in a pause"

A tool call covers the events after its `tool_start` and before its
`tool_end` in the event stream; a user wait, the events after its
`user_wait_start` and before its `user_wait_end`. A session is in at most
one pause at a time. Position in the stream decides, not the timestamp. If
an eviction and a `tool_start` have the same timestamp, the one earlier in
the stream happened first.

### What counts as an eviction

A `block_removed` for a block the replica held, or an `all_blocks_cleared`
on a replica holding it. Removing a block a replica doesn't hold is not an
eviction and is ignored.

## Guarantees

For every request:

- **Partition:** every computed token has exactly one cause.
- **Conservation:** hits plus computed tokens of all causes equal the
  prompt's length (full blocks × block size + tail).
- **Hits are a prefix:** no hit follows a computed block.
- **`tool_pause` and `user_wait` are sound:** each is only reported if a
  block of the request was actually evicted while that session was in that
  kind of pause.

These are proved in Lean for a model of the classifier, and the Rust code
is checked against that model (see [Verification](verification.md)).

## Worked examples

Block size 16 throughout. Each is a test in
[`tests/rules.rs`](../crates/kvscope-core/tests/rules.rs).

| Scenario | Result |
|---|---|
| Blocks 1–2 never seen, tail of 5 | 37 tokens `cold` |
| Blocks 1–2 cached on `R`, request for 1–3 | 32 hits, 16 `cold` |
| Block 1 cached only on replica 1, request on replica 0 | 16 `wrong_replica` |
| Session 7 starts a tool call, block 1 evicted, tool call ends, session 7 requests block 1 | 16 `tool_pause` |
| Same, but the tool call was session 8's | 16 `capacity` |
| Eviction in the stream right after `tool_end` | `capacity`: the call had ended |
| Blocks 1–3 cached, block 2 evicted during a tool call, request for 1–4 | 16 hits, 32 `tool_pause` (block 3 inherits), 16 `cold` |
| Session 7 waits on its user, block 1 evicted, the user replies, session 7 requests block 1 | 16 `user_wait` |
| Same, but the user wait was session 8's | 16 `capacity` |
| Block 1 evicted during a user wait, block 2 during a later tool call, request for 1–2 | 16 `user_wait`, 16 `tool_pause` (each missed block has its own cause) |

## Why `user_wait` exists

kvscope's first version had one pause cause, `tool_pause`. `user_wait` was
added in December 2026 after looking at published measurements of real
agent workloads, which show two very different kinds of pause:

| Pause | Source | Measured |
|---|---|---|
| Tool execution | Microsoft, GitHub Copilot agent traces ([PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2026/08/ghcp_traces-6.pdf)) | median 166 ms, mean 16.7 s, P90 4.4 s, P99 79 s |
| Gap between LLM calls within a turn (agent waiting on its tools) | same | P50 1.2 s, P95 37 s |
| Gap between LLM calls across turns (agent waiting on its user) | same | P50 172 s, P95 ~75 min |
| Tool calls | UW SyFI TraceLab ([blog](https://syfi.cs.washington.edu/blog/2026-06-25-tracelab/)) | mean ~18 s; calls under 1 s are ~61% of calls but ~1% of tool time; the ~4% over a minute are ~85% of tool time |
| Human wait between requests | same | median ~1.4 min, mean 46.7 min |

The Microsoft study also finds prefix-cache hit rates of about 95% for
idle gaps under 2 minutes, about 70% at 2–10 minutes, and about 0–5%
beyond 10 minutes.

So most tool pauses are short, and the longest pauses are waits for the
user. With only `tool_pause`, an eviction during a user wait was reported
as `capacity`, hiding the longest pauses in real workloads behind general
memory pressure. They are separate causes because they point to different
fixes: protecting a session's cache through a tool call costs seconds of
memory, while holding it through a user wait can cost minutes to hours,
where offloading to CPU memory or SSD is the likelier answer.

Both studies have limits. Microsoft's traces are client-side, with no
engine-side data on memory pressure; TraceLab notes its traces may lean
toward its own lab's projects. kvscope's own results report the pause
lengths of whatever workload they replay, so they can be compared with
these.
