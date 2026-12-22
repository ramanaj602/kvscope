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
   4. `capacity`: anything else (evicted outside `S`'s tool calls, or by a
      cache reset).
3. **After the first miss, cached blocks inherit its cause.** A block still
   cached on `R` but after a miss can't be reused, so it takes the cause of
   the first missed block.
4. **The tail is `cold`.** Its tokens are new content the engine never
   cached. Reports also show the tail on its own (`tail_tokens`), since it
   is computed on every request regardless of the cache.

### What counts as "in a tool call"

A tool call covers the events after its `tool_start` and before its
`tool_end` in the event stream. Position in the stream decides, not the
timestamp. If an eviction and a `tool_start` have the same timestamp, the
one earlier in the stream happened first.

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
- **`tool_pause` is sound:** it is only reported if a block of the request
  was actually evicted while that session was in a tool call.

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
