# Results

Runs from December 24–28, 2026: five on an L40S and eight on H100 NVLs, plus
two routing runs by Kevin Zimmerman on a desktop GPU.

All runs replay real coding-agent sessions against vLLM 0.35.0 serving
Qwen3-8B (bf16, prefix caching on, YaRN to a 131,072-token context), and
classify every computed prompt token by cause with `kvscope analyze`. How a
run works, and why the numbers can be trusted, is in [harness](harness.md).
The raw files for each run (vLLM's events, the replay's log, the merged log
and the reports) are kept and can be re-analyzed.

> **Correction, December 28.** An earlier version of this page judged each
> request's cache hits at the moment the harness sent it. vLLM looks up the
> cache when it *admits* the request, which under load can be a minute
> later, and blocks evicted in between were wrongly counted as hits. A run
> with vLLM's own counters exposed it: kvscope said 66.6% of prompt tokens
> were served from the GPU cache, vLLM said 47.3%. `kvscope merge` now places
> each request at its admission, and every run on this page was re-analyzed
> from its recorded files. Tool-pause and user-wait losses did not change;
> hit rates fell, and a new, larger loss appeared: blocks evicted while a
> request waited in vLLM's queue. The tier simulation figures were also
> recomputed, after fixing a block-size error in them.

> **Correction, December 31.** Until now this page called every computed
> prompt token "recomputed". That included `cold` tokens: new content the
> model sees for the first time, which has to be computed whatever the cache
> does. The tables now show both: **computed** (everything the GPU had to
> prefill, as before) and **recomputed** (computed minus `cold`: tokens that
> were cached once and lost). The causes were always separate, so no cause
> figure changes. The headline does at light load: with 4 TraceBench agents
> on the H100, the 4.6% computed was almost all new tokens, and only 0.1%
> was recomputed. A session that pauses and never returns adds nothing to
> either figure: tokens are counted only when a request needs them.

## Summary

- **kvscope now matches vLLM's own numbers.** On the run where vLLM's exact
  counters were recorded, kvscope's GPU hit tokens are within 0.6% of
  vLLM's (29,834,944 against 29,999,296). On seven more runs its hit rate is
  within one point of the one vLLM logs.
- **Packing agents onto a GPU throws away most of the work.** On an H100
  with 4 TraceBench agents, 95% of prompt tokens came from the cache and
  the rest were new: almost nothing (0.1%) was recomputed. With 12 agents,
  44% of prompt tokens were recomputed, work the GPU had already done and
  lost; with 20, **85%**. Twelve real Claude Code sessions did the same:
  87% recomputed.
- **The biggest single loss is the queue.** A request waiting for vLLM to
  admit it doesn't protect its cached blocks, so other agents' work evicts
  them just before they are needed. At 12 agents this cost 26% of all
  prompt work, at 20 agents 54%, and on 12 Claude Code sessions 69%.
- **Pauses are the second.** Tool calls cost 18% of prompt work at 12
  TraceBench agents and 31% at 20; on Claude Code sessions, tool calls and
  user waits together cost 18%.
- **Past a point, more agents means less work done.** From 12 to 20
  agents the H100 served 19% fewer prompt tokens in the same two hours,
  and the median time to first token went from 1.3 s to 64 s.
- **Compressed time hides the pause loss and inflates the queue loss.**
  Replaying the same sessions with pauses divided by 50, as TraceBench's own
  benchmark does, cut the tool-pause loss from 18.3% to 1.0% of prompt
  tokens, and raised recompute from 44% to 70% of prompt tokens, almost all of it in
  the queue: a different problem from the one real agents have.
- **A CPU offload tier helped in a real run.** With vLLM's CPU offload on
  (64 GB), the same 12-agent workload served 16% more prompt tokens in two
  hours, and vLLM read 23% of all prompt tokens back from CPU memory instead
  of recomputing them.
- **Routing by cache matters.** On two replicas, sending requests to a
  random replica instead of keeping each session on one cost about 8 points
  of hit rate by vLLM's own numbers. On that setup, a hybrid model, kvscope's
  hit rates don't yet match vLLM's ([routing](#routing-across-replicas)).
- **The go/no-go gate is passed, on TraceBench.** Tool pauses are 34–37% of
  computed tokens there under pressure (36–41% of recomputed ones), against
  a 15% threshold. On Claude Code
  sessions they are below it (6–14%), with user waits adding 9–36%.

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

A second H100 NVL pod, set up from scratch on December 28, measured the same
speeds to within 2% at every length.

The first pod's local disk wrote at 3.8 GB/s and read at 1.1 GB/s (`dd`,
one stream, direct I/O); the second read at only 0.4 GB/s. Local disks vary
between machines, and one `dd` stream understates what a parallel reader
gets, so the tier simulation uses a range of speeds rather than either one.

## Checked against vLLM

kvscope's cache hits come from vLLM's KV events and the harness's log; vLLM
also counts its own hits. The two should agree, and do. vLLM's log line
`Prefix cache hit rate` is its rate over recent requests; the offload run
also saved vLLM's exact counters before and after the replay.

| Run | Requests | vLLM | kvscope | kvscope, timed at send (old) |
|---|---|---|---|---|
| `h100-tb01-c12-cpu64`, exact counters | 1,157 | 47.3% | 47.0% | 66.6% |
| `h100-tb01-c4` | 858 | 95.4% | 95.4% | 95.4% |
| `h100-tb01-c12` | 1,040 | 50.4% | 50.2% | 76.2% |
| `h100-tb01-c20` | 932 | 11.4% | 8.4% | 62.2% |
| `h100-tb01-c12-x50` | 1,220 | 17.7% | 25.2% | 94.3% |
| `h100-cc-c4` | 387 | 87.3% | 86.6% | 86.8% |
| `h100-cc-c12` | 631 | 9.4% | 5.0% | 73.8% |
| `tb01-c2` | 379 | 91.6% | 91.5% | 92.6% |
| `tb01-c4` | 446 | 57.7% | 57.8% | 81.8% |
| `tb01-c4-x50b` | 489 | 42.6% | 42.6% | 93.5% |
| `cc-c2` | 116 | 74.1% | 73.5% | 82.5% |
| `cc-c4` | 154 | 14.2% | 11.1% | 68.7% |

The runs that differ by more than a point are the most crowded. There vLLM's
logged rate covers only its most recent requests (the compressed H100 run
had more requests than that window), and it counts a request that vLLM
preempted and admitted again a second time, with its own blocks then cached.
Neither applies to the offload run's exact counters.

## TraceBench: every gap is a tool call

Window 1 of [TraceBench](https://particle.ai/blog/tracebench-agentic), real
pause lengths unless marked. Two-hour runs; the compressed runs replay the
same sessions to the end. Its tool gaps have a median of 2.6 s, p95 55 s and
p99 235 s. Losses are shares of all prompt tokens. Computed is everything
the GPU prefilled; recomputed is computed minus `cold`, the tokens it had
cached once and lost. `queued` is the part of
`capacity` lost while requests waited in vLLM's queue (see below).

| Run | GPU | Agents | Pauses | Requests | Cache hits | Computed | Recomputed | `tool_pause` | `capacity` (queued) | `cold` | TTFT p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `tb01-c2` | L40S | 2 | real | 379 | 91.5% | 8.5% | 2.5% | 1.2% | 1.3% (1.0%) | 6.0% | 0.4 s / 9.9 s |
| `tb01-c4` | L40S | 4 | real | 446 | 57.8% | 42.2% | 36.2% | 12.0% | 24.2% (24.0%) | 6.0% | 1.4 s / 109 s |
| `tb01-c4-x50b` | L40S | 4 | ÷50 | 489 | 42.6% | 57.4% | 52.2% | 0.9% | 51.3% (51.0%) | 5.3% | 18 s / 135 s |
| `h100-tb01-c4` | H100 | 4 | real | 858 | 95.4% | 4.6% | 0.1% | 0.0% | 0.1% (0.0%) | 4.6% | 0.2 s / 1.3 s |
| `h100-tb01-c12` | H100 | 12 | real | 1,040 | 50.2% | 49.8% | 44.3% | 18.3% | 26.0% (26.0%) | 5.5% | 1.3 s / 91 s |
| `h100-tb01-c12-x50` | H100 | 12 | ÷50 | 1,220 | 25.2% | 74.8% | 70.2% | 1.0% | 69.2% (69.1%) | 4.5% | 41 s / 135 s |
| `h100-tb01-c20` | H100 | 20 | real | 932 | 8.4% | 91.6% | 84.8% | 30.8% | 54.0% (53.8%) | 6.8% | 64 s / 173 s |

[TripleKV](https://arxiv.org/abs/2611.25112), on different agent
benchmarks and also on one H100 NVL with up to 20 agents, likewise finds
that recomputation grows with the number of agents
([related work](related-work.md)).

`wrong_replica` is 0 throughout, since these runs use a single replica.
TraceBench labels every gap as a tool call, so the user-wait cutoff makes no
difference to these runs.

## cc-traces: tool calls and user waits

[SemiAnalysis cc-traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126),
recorded Claude Code sessions. Gaps longer than 30 minutes are capped
(`--max-gap 1800`). Main-agent gaps have a median of 5.0 s and p95 229 s,
and 14.5% of them are 60 s or longer. Shares of all prompt tokens, at the
default 60 s user-wait cutoff.

| Run | GPU | Agents | Requests | Cache hits | Computed | Recomputed | `tool_pause` | `user_wait` | `capacity` (queued) | `cold` | TTFT p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cc-c2` | L40S | 2 | 116 | 73.5% | 26.5% | 20.3% | 2.1% | 9.3% | 8.9% (8.9%) | 6.1% | 1.3 s / 199 s |
| `cc-c4` | L40S | 4 | 154 | 11.1% | 88.9% | 80.7% | 7.2% | 15.5% | 58.0% (57.6%) | 8.3% | 148 s / 451 s |
| `h100-cc-c4` | H100 | 4 | 387 | 86.6% | 13.4% | 6.9% | 1.5% | 4.6% | 0.8% (0.2%) | 6.5% | 0.3 s / 11 s |
| `h100-cc-c12` | H100 | 12 | 631 | 5.0% | 95.0% | 87.4% | 7.3% | 10.4% | 69.7% (68.8%) | 7.6% | 115 s / 319 s |

cc-traces doesn't say which gaps were tool calls, so the split between the
two depends on the cutoff; their sum doesn't. As shares of computed
tokens:

| Run, tool / user | 30 s | 60 s | 120 s |
|---|---|---|---|
| `cc-c4` | 3.5% / 22.0% | 8.1% / 17.4% | 9.5% / 16.0% |
| `h100-cc-c4` | 8.9% / 36.3% | 11.2% / 34.0% | 13.6% / 31.6% |
| `h100-cc-c12` | 5.6% / 13.0% | 7.7% / 10.9% | 10.0% / 8.5% |

On TraceBench's labelled tool calls, a 60 s cutoff mislabels 4.7% of tool
calls as user waits (8.4% at 30 s, 2.4% at 120 s).

Caveats for these runs:

- **Few sessions.** A two- or three-hour replay covers only 4–15 Claude
  Code sessions, because each runs for a long time. The numbers describe
  those sessions, not Claude Code in general.
- **Truncated contexts.** Real sessions grow past the 131,072-token limit,
  so 5–17% of prompt tokens were cut (`--max-model-len`). Longer contexts
  fill the cache faster, so the real loss is likely higher, not lower.
- **`cc-c4` on the L40S had 8 failed requests,** all at a 600 s client
  timeout that was raised to 1,800 s afterwards. The H100 runs had none.
- `h100-cc-c4` ran for 2 hours; the others for 3.

## Routing across replicas

Kevin Zimmerman ran kvscope on two vLLM replicas sharing one RTX 5060 Ti
(16 GB), serving Qwen3.5-0.8B, a hybrid model (Mamba layers plus attention)
with 576-token cache blocks. Four TraceBench agents, window 1, one hour,
`--max-model-len 32768`, with both replicas' caches pinned to the same size
(217,956 tokens). `--routing sticky` keeps each session on one replica;
`--routing random` sends each request to a random replica, like a load
balancer that ignores the cache.

**A cache-unaware load balancer loses a lot, by every measure.** By vLLM's
own logged hit rates, random routing costs about 8 points (90.6% and 89.0%
on the two replicas with sticky routing, 83.3% and 80.5% with random). By
kvscope's count it costs about 25:

| Share of prompt tokens | Sticky | Random |
|---|---|---|
| Cache hits | 86.5% | 61.9% |
| Computed | 13.5% | 38.1% |
| Recomputed (computed minus `cold`) | 7.1% | 31.7% |
| `wrong_replica` | 2.1% | 14.5% |
| `capacity` | 4.7% | 12.9% |
| `tool_pause` | 0.3% | 4.3% |
| `cold` | 6.4% | 6.4% |

**On this hybrid model kvscope's hit rates do not yet match vLLM's**: 3–4
points low with sticky routing and about 20 points low with random. On the
standard attention model used everywhere else on this page they match. The
cause isn't known yet; [issue #19](https://github.com/ramanaj602/kvscope/issues/19)
lists the candidates and the per-request check that will settle it. Until
then, treat the kvscope column above as showing where the loss comes from,
not its exact size.

Sticky routing's 2.1% `wrong_replica` is real: TraceBench sessions share
prefixes, so a block a session needs can be cached on the other replica
even though the session itself never moves. Routing by cached content, as
llm-d does, rather than by session, would catch it.

Before December 28, sticky routing hashed session ids in a way that put
runs of four consecutive sessions on the same replica; Kevin found it on an
earlier run of this setup. These numbers are with the fix. The 32k context
limit cut about 47% of the window's prompt tokens, and this is a small model
on one consumer GPU: a routing result, not a density one.

## The queue

vLLM admits a request when it has room for it, and only then looks up its
cached prefix and protects those blocks. Until then, the request's blocks are
like any other unreferenced blocks: the least recently used go first when
another request needs room. A request that has waited a while in the queue is
exactly such a block owner, so under load vLLM evicts the prefix of the very
request it is about to run.

kvscope classifies an eviction outside any pause as `capacity`. With
requests placed at admission, `capacity` therefore includes the blocks lost
while queued; analyzing the same run with requests placed at send
(`kvscope merge --at send`) gives the part that was not, and the difference
is the `queued` figure in the tables. At 12–20 agents nearly all of
`capacity` is queued.

The queue and the pauses share a remedy: evict knowing which requests are
about to need their blocks. A queued request needs them soonest of all.

## Real time against compressed time

Some agentic benchmarks divide recorded pauses to keep clients busy;
TraceBench divides them by 50. We replayed the same sessions, on the same
engine, with `--pause-scale 1` and `--pause-scale 0.02`:

| Share of prompt tokens | L40S, 4 agents | H100, 12 agents |
|---|---|---|
| `tool_pause`, real time | 12.0% | 18.3% |
| `tool_pause`, ÷50 | 0.9% | 1.0% |
| Computed in all, real time | 42.2% | 49.8% |
| Computed in all, ÷50 | 57.4% | 74.8% |
| Recomputed (computed minus `cold`), real time | 36.2% | 44.3% |
| Recomputed, ÷50 | 52.2% | 70.2% |
| TTFT p50, real time / ÷50 | 1.4 s / 18 s | 1.3 s / 41 s |

Compression hides 92–95% of the pause loss, and replaces it with a larger
queue loss, because agents that would be waiting on tools all send at once.
A compressed benchmark measures a different system from the one real agents
use: a change that helps real agents, such as keeping paused sessions'
cache, barely shows up in it.

The compressed runs play every session to the end, so they process more
tokens than the two-hour real-time runs. The comparison uses shares, not
totals.

## A real CPU offload tier

`h100-tb01-c12-cpu64` repeats `h100-tb01-c12` (12 TraceBench agents, two
hours) on a freshly set-up H100 NVL pod, with vLLM's own CPU offload on
(`OffloadingConnector`, 64 GB of host memory). vLLM writes each block to
CPU when it is first made and, at admission, reads back any part of the
prefix the GPU has lost.

| | Without offload | With 64 GB CPU offload |
|---|---|---|
| Requests in two hours | 1,040 | 1,157 |
| Prompt tokens served | 54.9M | 63.5M (+16%) |
| From the GPU cache | 50.2% (kvscope) | 47.3% (vLLM) |
| Read back from CPU | – | 22.8% (vLLM) |
| Computed | 49.8% | 29.9% (vLLM) |
| Recomputed (computed minus `cold`) | 44.3% | about 24.8% |

The tier turned about 40% of the computed tokens, and about 44% of the
recomputed ones, into reads from CPU memory, and the GPU served 16% more
prompt tokens in the same time. New tokens can't come from a tier, so the
recomputed share is the one a tier can reduce. With offload on, the
recomputed figure is vLLM's computed share minus kvscope's `cold` share
(5.1%): kvscope can't tell a block read back from CPU from one computed
again, since both appear as new blocks on the GPU.

## The go/no-go gate

The work after kvscope (keeping paused sessions' cache, prefetching it back
from a tier) only pays off if tool pauses cause a meaningful share of the
waste. The gate: if `tool_pause` is **less than 15%** of computed tokens,
on both workloads, that line of work stops, and these results are published
as they are. `user_wait` is reported alongside, since it points to a
different fix.

**Status: passed, on TraceBench.** There `tool_pause` is 28.5% of computed tokens
(L40S, 4 agents), 36.7% (H100, 12 agents) and 33.6% (H100, 20 agents), and
0% when the cache isn't under pressure. On cc-traces it is below the
threshold: 5.6–10.0% at 12 sessions and 8.9–13.6% at 4 on the H100,
depending on the user-wait cutoff, with `user_wait` a further 8.5–36.3%.
Before the correction above, the queued losses were counted as hits, which
made `tool_pause` a much larger share (66–82% on TraceBench).

The gate was set on computed tokens before the runs, and stays that way
here. As a share of recomputed tokens, the waste a cache could save,
`tool_pause` is larger: 33.2%, 41.2% and 36.3% on those TraceBench runs,
and on cc-traces 6.1–10.9% at 12 sessions and 17.5–26.6% at 4. That last
figure would clear the threshold, but at 4 sessions the H100 recomputed only
6.9% of prompt tokens, so it is a large share of a small loss.

The larger finding is the queue: at realistic density it is the biggest
avoidable loss on both workloads.

## Tier simulation

`kvscope simulate` replays each merged run against a tier under the GPU
cache: what vLLM evicts goes to CPU memory or SSD, and a later request
reads it back instead of recomputing it. How it works, and what it leaves
out, is in [Tier simulation](simulation.md). Prefill times come from the
H100 calibration above. These are estimates: they leave out queueing and
the agents speeding up.

**A tier big enough to hold what is evicted recovers nearly all of it.**
With requests timed at admission, the evicted blocks include those lost in
the queue, and a tier holds those too:

| Run | Prefill time, no tier | Computed, no tier | 64 GB CPU | 128 GB CPU | 256 GB CPU |
|---|---|---|---|---|---|
| `h100-tb01-c12` | 3,153 s | 49.8% | 12.3% (78% saved) | 5.7% (91%) | 5.5% (91%) |
| `h100-tb01-c20` | 4,351 s | 91.6% | 45.0% (51%) | 14.1% (85%) | 6.8% (94%) |
| `h100-cc-c12` | 5,632 s | 95.0% | 60.4% (35%) | 25.7% (73%) | 8.8% (92%) |

Computed is the share of prompt tokens; in brackets, the share of prefill
time saved. At 256 GB what is left is essentially the `cold` tokens (5.5%,
6.8% and 7.6%): the tier recovers nearly everything that was recomputed. Written on eviction, LRU eviction in the tier.

**Checked against the real run, the simulator gets the shape right and the
64 GB point wrong.** Replaying `h100-tb01-c12-cpu64` with a 64 GB tier
written the way vLLM writes (`--write-through`), it predicts 9.1M tokens
read back from CPU; vLLM read 14.5M, so the estimate is about 37% low. At
this load 64 GB holds about 434,000 tokens, slightly less than the GPU's
own cache, and the result is on a steep part of the curve: 1.0M at 32 GB,
9.1M at 64 GB, 22.8M at 96 GB, then flat at about 30M from 128 GB up. Small
differences in what vLLM chooses to store move it a lot there. Above about
128 GB every variant agrees.

**Protecting paused sessions in the tier doesn't help.** A tier policy that
evicts the blocks of running sessions before those of paused ones did worse
than LRU when the tier was small (on `h100-cc-c12` with 64 GB, 15% of
prefill time saved against 35%), because the running sessions include the
queued ones, now the largest loss. A policy that protects any session about
to come back, queued or paused, is the next thing to try.

**SSD speed decides latency, not savings.** A tier with room saves the same
prefill time whatever its speed; the read speed decides whether a resumed
request starts sooner or later.

| Tier, `h100-tb01-c12` | TTFT change, median | Slowest 5% | Median with prefetch |
|---|---|---|---|
| CPU memory, 25 GB/s | −3.8 s | −0.3 s | −4.1 s |
| SSD, 5 GB/s | −2.8 s | −0.2 s | −4.0 s |
| SSD at 1.1 GB/s (the first pod's disk) | +1.4 s | +2.2 s | −4.0 s |

These are changes for the requests that read from the tier: read time minus
the prefill time saved, without queueing. At 1.1 GB/s reading a long
context back is slower than recomputing it, so the GPU is freed but the
agent waits longer, unless the read is started during the pause or while the
request is queued.

**SSD endurance needs planning.** With room to spare, the tier takes about
5–6 TB a day at these loads, so a drive rated at one drive write per day
needs to hold 5–6 TB; a small tier churns far more (26–57 TB a day at
64 GB).
