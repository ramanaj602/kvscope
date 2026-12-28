# Overview

kvscope answers one question about an inference server running AI agents:
**when prompt tokens had to be computed again, why?**

## The problem

An inference engine keeps the attention keys and values (the *KV cache*) of
recent prompts so that a request sharing a prefix with an earlier one can
skip recomputing it. Memory is limited, so engines evict cached blocks,
usually the least recently used.

Agents work in a loop: generate, call a tool (search, run code, call an
API), wait seconds to minutes, then send a new request whose prompt is the
whole conversation so far. While the agent waits, its cached prefix is the
least recently used thing on the server, so it is a prime eviction
candidate right before the agent comes back for it. The engine then
recomputes the whole prefix, which costs GPU time and delays the first
output token.

Engines report hit rates. They don't report *why* a miss happened, and each
reason has a different fix. Those fixes exist in other systems; see
[Related work](related-work.md).

## What kvscope measures

kvscope reads the engine's KV-cache events (blocks stored and evicted, per
replica) and the agent harness's tool start and end events. For every
prefill request it reports how many prompt tokens were served from cache
and gives every computed token exactly one cause:

| Cause | Meaning | Points toward |
|---|---|---|
| `cold` | Never cached anywhere: new content | Nothing to fix |
| `wrong_replica` | Cached right now, but on another replica | Session-aware routing |
| `tool_pause` | Evicted while this session was waiting on a tool call | Protecting paused sessions' cache |
| `user_wait` | Evicted while this session was waiting on its user | Offloading idle sessions to CPU memory or SSD |
| `capacity` | Evicted while the session wasn't paused, mostly while its request waited in the engine's queue | Protecting queued requests' cache, more memory, or a cheaper tier |

The exact rules are in [How tokens are classified](classification.md).

## What it doesn't do

- It doesn't change engine behavior. It observes events and reports.
- Its classifier counts tokens, not time. `kvscope replay` records each
  request's time to first token and total time alongside, and
  `kvscope calibrate` measures what a computed token costs on a given GPU.
