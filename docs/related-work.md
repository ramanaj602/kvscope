# Related work

kvscope is not the first work to notice that agents lose KV cache while they
pause. Several systems already fix parts of the problem, and one research
system measures it in a similar way. This page says what each one does and
where kvscope differs. As of December 2026.

## In short

kvscope is meant to show how much juice is left to squeeze, not to claim
the problem is new. The fixes exist: keeping a paused session's cache with
a time-to-live, evicting by workflow instead of recency, prefetching before
an agent returns, and routing by where blocks live. kvscope measures, on a
deployment's own traffic, how much prefill is still recomputed after
pauses, and which of those fixes would recover it. It runs against an
unmodified vLLM, using the KV events vLLM already publishes.

## Systems that fix it

| Work | What it does | How kvscope relates |
|---|---|---|
| [Continuum](https://arxiv.org/abs/2511.02230) (UC Berkeley, ICLR 2026) | Pins a request's KV cache in GPU memory with a time-to-live when the request ends in a tool call, with the TTL set from the reload cost and the tool's past durations. | The fix for `tool_pause`. kvscope measures how much a deployment would gain from it, and how much of its loss is `user_wait` instead, which a tool-duration TTL doesn't cover. |
| [KVFlow](https://arxiv.org/abs/2507.07400) (UCSD and AWS, NeurIPS 2025) | Replaces LRU with eviction by an agent workflow graph ("steps to execution"), and prefetches KV from CPU before an agent runs. | Same diagnosis of LRU. KVFlow needs the workflow graph in advance; kvscope needs no knowledge of the agent beyond its pause events. |
| [NVIDIA Dynamo](https://developer.nvidia.com/blog/full-stack-optimizations-for-agentic-inference-with-nvidia-dynamo/) | Accepts a `cache_control` TTL from the agent harness and pins the prefix through tool-call gaps; priority eviction; a KV block manager across GPU, CPU, disk and remote storage. | Ships the fixes. Its agentic write-up reports aggregate hit rates, not misses by cause. |
| [llm-d](https://llm-d.ai/docs/guides/precise-prefix-cache-aware) (IBM, Google, Red Hat) | Subscribes to the engines' KV events, keeps a fleet-wide map of which replica holds which block on which tier, and routes requests to it. | Reads the same vLLM event stream as kvscope, to route rather than to explain. Cache-aware routing is the fix for `wrong_replica`. |
| [LMCache](https://github.com/LMCache/LMCache), SGLang HiCache | Offload KV to CPU memory and disk. | The fix for `user_wait` and `capacity`. `kvscope simulate` estimates what such a tier would save on a recorded run ([tier simulation](simulation.md)). |
| [Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | Exposes cache lifetime as a product: a 5-minute default and a 1-hour option at a higher write price. | Evidence that providers already manage pause retention in production. Their internal measurements aren't public. |

## Work that measures it

| Work | What it measures | How kvscope differs |
|---|---|---|
| [TripleKV](https://arxiv.org/abs/2611.25112) (UIUC and IBM Research, late 2026) | Builds a three-tier KV manager in a vLLM fork, and breaks misses down into cold, capacity, inclusion and replacement misses against Belady's optimal policy, on replayed agent benchmarks on one H100 NVL with up to 20 agents. Finds that recomputation grows with the number of agents, and attributes the avoidable misses to tool-call pauses. | The closest work. Its categories are cache-theory ones; kvscope's are the agent's state when a block was evicted (tool call, user wait, other replica), so each maps to one fix. TripleKV is a system plus a study; kvscope is a tool for any vLLM deployment. TripleKV doesn't model user waits. Its finding that recompute grows with agent count agrees with ours on different workloads. |
| [SyFI TraceLab](https://tracelab.cs.washington.edu/exp/prefix_cache/cache_hit_idle_relationship) (University of Washington) | Relates cache-hit rates in real Claude Code and Codex traces to the gap before each step. Finds misses cluster after long human waits, and that hit rates stay high after tool calls. | Infers eviction from timing, with no engine events. kvscope sees the engine's evictions directly, and replays those pauses against a real engine under controlled load. |

## What kvscope adds

These build on the work above rather than replace it:

- **Causes a deployment can act on.** Each computed token gets one cause
  from the agent's state when its block was evicted (tool call, user wait,
  other replica, plain capacity), read from vLLM's own KV events with no
  engine fork.
- **User waits and the queue alongside tool calls.** On Claude Code
  traffic, user waits cost more than tool calls; at realistic density the
  largest loss of all is blocks evicted while requests wait in the engine's
  queue ([results](results.md#the-queue)).
- **Checked against the engine.** kvscope's hit rates match vLLM's own
  counters, within 0.6% on a run where both were recorded
  ([results](results.md#checked-against-vllm)).
- **Real time against compressed time.** The same sessions replayed with
  real and with shrunk pauses: compression hides 92–95% of the pause loss
  ([results](results.md#real-time-against-compressed-time)), so a benchmark
  built that way would undercount what these fixes are worth.
- **Checked accounting.** The classification rules are proven in Lean to
  give each token exactly one cause and to conserve totals
  ([verification](verification.md)).

We may have missed work, especially inside companies that don't publish.
Corrections are welcome as issues.
