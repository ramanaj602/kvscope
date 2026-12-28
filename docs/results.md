# Results

Runs from December 24–26, 2026: five on an L40S and seven on an H100 NVL.

All runs replay real coding-agent sessions against vLLM 0.35.0 serving
Qwen3-8B (bf16, prefix caching on, YaRN to a 131,072-token context), and
classify every computed prompt token by cause with `kvscope analyze`. How a
run works, and why the numbers can be trusted, is in [harness](harness.md).
The raw files for each run (vLLM's events, the replay's log, the merged log
and the reports) are kept and can be re-analyzed.

## Summary

- **Whether pauses cost anything depends on how hard the GPU is packed.**
  With 4 TraceBench agents on an H100 their contexts fit in the cache, and
  tool pauses caused no recompute at all. With 12 agents the cache filled,
  and tool pauses caused **77% of all recompute: 18% of every prompt token
  was work the GPU had already done once.** At 20 agents it was **31%**.
  The same 4 agents on an L40S, with a third of the memory, lost 12% of
  prompt tokens to tool pauses.
- **Past a point, more agents means less work done.** From 12 to 20
  agents the H100 served 19% fewer prompt tokens in the same two hours,
  and the median time to first token went from 1.3 s to 64 s: recompute
  used up the capacity the extra agents were meant to use.
- **Under pressure, paused sessions absorb nearly all evictions.** At 12
  and 20 agents, plain `capacity` evictions were under 1% of recompute. vLLM evicts the
  least recently used blocks, and those belong to sessions waiting on a tool.
- **Compressed time hides the problem.** Replaying the same sessions with
  pauses divided by 50, as TraceBench's own benchmark does, cut the
  tool-pause loss from 18.3% to 1.0% of prompt tokens on the H100 (and from
  12.0% to 0.9% on the L40S): about 95% of it disappears. It also made
  latency look far worse than real use (median time to first token 41 s
  against 1.3 s), because every agent sends at once.
- **Real Claude Code sessions show the same loss.** On cc-traces at 12
  sessions, pauses caused 67% of recompute on the H100 and **17.7% of
  prompt tokens**, against 18.3% for TraceBench at the same density. Tool
  pauses and user waits split it roughly evenly. Even at 4 sessions,
  pauses cost 6.1% of prompt tokens: these contexts are much longer than
  TraceBench's, and users step away for minutes.
- **The go/no-go gate is passed on both workloads.** `tool_pause` is
  77–82% of computed tokens on TraceBench under pressure, and 20–36% on
  cc-traces at 12 sessions (depending on the user-wait cutoff), against a
  15% threshold.

## The hardware

| | L40S | H100 NVL |
|---|---|---|
| GPU memory | 46 GB | 94 GB |
| KV cache (vLLM, 90% utilization) | 169,472 tokens | 472,064 tokens |

KV for Qwen3-8B is about 144 KiB per token, so a single 127k-token session
takes about a quarter of the H100's cache and three-quarters of the L40S's.

Measured on the H100 with `pod-run.sh calibrate` (one prompt at a time,
median of three):

| Prompt tokens | Compute from scratch | From cache | Prefill speed |
|---|---|---|---|
| 8,192 | 0.46 s | 28 ms | 19,000 tok/s |
| 16,384 | 0.99 s | 35 ms | 17,000 tok/s |
| 32,768 | 2.49 s | 48 ms | 13,400 tok/s |
| 65,536 | 6.89 s | 77 ms | 9,600 tok/s |
| 98,304 | 13.41 s | 103 ms | 7,400 tok/s |
| 126,976 | 20.62 s | 125 ms | 6,200 tok/s |

The pod's local disk wrote at 3.8 GB/s and read at 1.1 GB/s (`dd`, one
stream, direct I/O). At 1.1 GB/s, reading a session's KV back takes about as
long as recomputing it up to roughly 100k tokens; above that, reading wins.
A single `dd` stream understates what a parallel reader gets, so the SSD
simulation will use a range of speeds rather than this one figure.

## TraceBench: every gap is a tool call

Window 1 of [TraceBench](https://particle.ai/blog/tracebench-agentic), real
pause lengths unless marked. Two-hour runs; the compressed runs replay the
same sessions to the end. Its tool gaps have a median of 2.6 s, p95 55 s and
p99 235 s.

| Run | GPU | Agents | Pauses | Requests | Cache hits | `tool_pause` share of computed | `tool_pause` share of prompt | TTFT p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `tb01-c2` | L40S | 2 | real | 379 | 92.6% | 15.8% | 1.2% | 0.4 s / 9.9 s |
| `tb01-c4` | L40S | 4 | real | 446 | 81.8% | 66.0% | 12.0% | 1.4 s / 109 s |
| `tb01-c4-x50b` | L40S | 4 | ÷50 | 489 | 93.5% | 14.5% | 0.9% | 18 s / 135 s |
| `h100-tb01-c4` | H100 | 4 | real | 858 | 95.4% | 0.0% | 0.0% | 0.2 s / 1.3 s |
| `h100-tb01-c12` | H100 | 12 | real | 1,040 | 76.2% | 76.6% | 18.3% | 1.3 s / 91 s |
| `h100-tb01-c12-x50` | H100 | 12 | ÷50 | 1,220 | 94.3% | 17.9% | 1.0% | 41 s / 135 s |
| `h100-tb01-c20` | H100 | 20 | real | 932 | 62.2% | 81.5% | 30.8% | 64 s / 173 s |

[TripleKV](https://arxiv.org/abs/2611.25112), on different agent
benchmarks and also on one H100 NVL with up to 20 agents, likewise finds
that recomputation grows with the number of agents and that the avoidable
misses come from tool-call pauses ([related work](related-work.md)).

The rest of the computed tokens are almost all `cold`: first-time prefill
that no cache could have avoided. `capacity` is 0–4% in every run, and
`wrong_replica` is 0 throughout, since these runs use a single replica.

TraceBench labels every gap as a tool call, so the user-wait cutoff makes no
difference to these runs; the 30, 60 and 120 s reports are identical.

## cc-traces: tool calls and user waits

[SemiAnalysis cc-traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126),
recorded Claude Code sessions. Gaps longer than 30 minutes are capped
(`--max-gap 1800`). Main-agent gaps have a median of 5.0 s and p95 229 s,
and 14.5% of them are 60 s or longer.

| Run | GPU | Agents | Requests | Cache hits | `tool_pause` | `user_wait` | Pauses, share of prompt | TTFT p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `cc-c2` | L40S | 2 | 116 | 82.5% | 12.2% | 52.9% | 11.4% | 1.3 s / 199 s |
| `cc-c4` | L40S | 4 | 154 | 68.7% | 23.0% | 49.5% | 22.7% | 148 s / 451 s |
| `h100-cc-c4` | H100 | 4 | 387 | 86.8% | 11.4% | 34.6% | 6.1% | 0.3 s / 11 s |
| `h100-cc-c12` | H100 | 12 | 631 | 73.8% | 27.8% | 39.6% | 17.7% | 115 s / 319 s |

`tool_pause` and `user_wait` are shares of computed tokens, at the default
60 s user-wait cutoff. cc-traces doesn't say which gaps were tool calls, so
the split between the two depends on the cutoff; their sum doesn't:

| Run | 30 s | 60 s | 120 s |
|---|---|---|---|
| `cc-c4`, tool / user | 10.1% / 62.4% | 23.0% / 49.5% | 27.1% / 45.4% |
| `h100-cc-c4`, tool / user | 9.1% / 36.9% | 11.4% / 34.6% | 13.8% / 32.2% |
| `h100-cc-c12`, tool / user | 20.2% / 47.1% | 27.8% / 39.6% | 36.4% / 31.0% |

On TraceBench's labelled tool calls, a 60 s cutoff mislabels 4.7% of tool
calls as user waits (8.4% at 30 s, 2.4% at 120 s).

Caveats for these runs:

- **Few sessions.** A two- or three-hour replay covers only 4–15 Claude
  Code sessions, because each runs for a long time. The numbers describe those
  sessions, not Claude Code in general.
- **Truncated contexts.** Real sessions grow past the 131,072-token limit,
  so 5–17% of prompt tokens were cut (`--max-model-len`). Longer contexts
  fill the cache faster, so the real loss is likely higher, not lower.
- **`cc-c4` on the L40S had 8 failed requests,** all at a 600 s client
  timeout that was raised to 1,800 s afterwards. Its queueing was severe
  (median time to first token 148 s), so its figures are approximate. The
  H100 run had no failures.
- `h100-cc-c4` ran for 2 hours; the others for 3.

## Real time against compressed time

Some agentic benchmarks divide recorded pauses to keep clients busy;
TraceBench divides them by 50. We replayed the same sessions, on the same
engine, with `--pause-scale 1` and `--pause-scale 0.02`:

| | L40S, 4 agents | H100, 12 agents |
|---|---|---|
| `tool_pause` share of prompt, real time | 12.0% | 18.3% |
| `tool_pause` share of prompt, ÷50 | 0.9% | 1.0% |
| Hidden by compression | 92% | 95% |
| TTFT p50, real time / ÷50 | 1.4 s / 18 s | 1.3 s / 41 s |

A compressed benchmark gets both halves wrong: it hides almost all of the
pause loss, and it overstates queueing, because agents that would be
waiting on tools are all sending at once. A change that helps a compressed
benchmark, such as a scheduler tuned for bursts, need not help real agents,
and a change that helps real agents, such as keeping paused sessions'
cache, barely shows up in one.

The compressed runs play every session to the end, so they process more
tokens than the two-hour real-time runs. The comparison uses shares, not
totals.

## The go/no-go gate

The work after kvscope (keeping paused sessions' cache, prefetching it back
from SSD) only pays off if tool pauses cause a meaningful share of the
waste. The gate: if `tool_pause` is **less than 15%** of computed tokens,
on both workloads, that line of work stops, and these results are published
as they are. `user_wait` is reported alongside, since it points to a
different fix.

**Status: passed on both workloads.** On TraceBench, `tool_pause` is 66%
(L40S, 4 agents), 77% (H100, 12 agents) and 82% (H100, 20 agents) of
computed tokens whenever the cache is under pressure, and 0% when it isn't.
On cc-traces at 12 sessions on the H100 it is 20–36% depending on the
user-wait cutoff, with `user_wait` a further 31–47%; at 4 sessions it was
9–14%, below the threshold.

The result is conditional: at low density there is nothing to recover. The
question for a deployment is how many agents' contexts share one GPU's
cache, and kvscope answers it from that deployment's own traffic.

## Tier simulation

`kvscope simulate` replays each merged run against a tier under the GPU
cache: what vLLM evicts goes to CPU memory or SSD, and a later request
reads it back instead of recomputing it. How it works, and what it leaves
out, is in [Tier simulation](simulation.md). Prefill times come from the
H100 calibration above. These are estimates, not measurements: they leave
out queueing and the agents speeding up, so they understate the latency
gain and say nothing yet about throughput. One real run with vLLM's CPU
offload is planned to check them.

**Most of the recompute is recoverable.** With 64 GB of CPU memory per GPU
(per replica), about four-fifths of the GPU's prefill time would have been
saved under pressure. What's left is almost all `cold`.

| Run | Prefill time, no tier | Computed, no tier | Computed with 64 GB CPU | Prefill saved | Writes |
|---|---|---|---|---|---|
| `h100-tb01-c12` | 1,428 s | 23.8% | 5.5% | 1,160 s (81%) | 1.5 TB/day |
| `h100-tb01-c20` | 1,688 s | 37.8% | 6.8% | 1,425 s (85%) | 1.5 TB/day |
| `h100-cc-c12` | 1,543 s | 26.2% | 8.1–8.7% | 1,114–1,161 s (72–75%) | 1.2–1.4 TB/day |

Ranges are LRU to pause-aware eviction. At 4 agents there is nothing to
recover (1.5% of prefill time on TraceBench).

**Pause-aware eviction matters when the tier is small.** A two-hour run
evicts about 125 GB of KV, so a 64 GB tier holds nearly all of what comes
back, and both policies do the same. With 16 GB, protecting the blocks of
paused sessions recovers much more:

| Run, 16 GB CPU tier | LRU | Pause-aware |
|---|---|---|
| `h100-tb01-c12`, prefill saved | 77.3% | 80.8% |
| `h100-tb01-c20`, prefill saved | 77.4% | 82.3% |
| `h100-cc-c12`, prefill saved | 34.1% | 61.8% |

The gap is widest on Claude Code sessions, whose user waits are long: LRU
drops a waiting session's blocks before it returns. A small tier also
writes far more (7–15 TB/day against 1.5), because blocks churn through it.

**How the tier is filled matters as much as its policy when it is small.**
vLLM's own CPU offload writes every block when it is made, not when the
GPU drops it, so a small tier fills with blocks the GPU still holds. On
`h100-tb01-c12` with 16 GB and LRU, that saves 40% of prefill time against
77% when only evicted blocks are written. With 64 GB both save 81%.

**SSD speed decides latency, not savings.** Every tier with room saves the
same prefill time; the read speed decides whether a resumed request starts
sooner or later.

| Tier, `h100-tb01-c12` | TTFT change, median | Slowest 5% | Median with prefetch |
|---|---|---|---|
| CPU memory, 25 GB/s | −2.7 s | −0.2 s | −2.9 s |
| SSD, 5 GB/s | −2.0 s | −0.1 s | −2.9 s |
| SSD at the pod's 1.1 GB/s | +0.8 s | +2.1 s | −2.9 s |

These are changes for the requests that read from the tier: read time minus
the prefill time saved. At the 1.1 GB/s this pod's disk measured, reading
a long context back is slower than recomputing it, so the GPU is freed but
the agent waits longer, unless the read is started during the pause. The
other runs look the same: on `h100-cc-c12` the median is −3.4 s from CPU
memory and about 0 s from the pod's SSD, with the slowest 5% at +2.1 s.

**SSD endurance is not the limit.** With room to spare, the tier takes
1.1–1.5 TB a day, within a 2 TB data-center drive rated at one drive write
per day.
