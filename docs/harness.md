# The agent harness

`kvscope replay` replays recorded agent sessions against vLLM and writes the
[harness log](trace-format.md#harness-logs) that `merge` combines with the
engine logs. It exists so kvscope is measured on real agent behavior, with
real pause lengths, rather than on a workload shaped to fit its premise.

```sh
kvscope replay --traces cc-traces.jsonl \
  --endpoint http://127.0.0.1:8000 --model Qwen/Qwen3-8B \
  --max-model-len 131072 --concurrency 12 --out harness.jsonl
```

It reads two public workloads, which complement each other:

| | [cc-traces](#input-public-claude-code-traces) (SemiAnalysis) | [TraceBench](#second-input-tracebench) (Particle) |
|---|---|---|
| Sessions | Claude Code sessions, across user turns | 5,000 episodes, one user turn each |
| Tool calls | Mixed with user waits; split by a cutoff | Every gap, by construction |
| User waits | Yes, at a cutoff | None |
| Subagents | Yes | Excluded |
| Sharing across sessions | Lost: block ids are per trace | Kept: one prefix tree per window |
| License | Apache-2.0 | Apache-2.0 |

## Input: public Claude Code traces

The harness reads traces in the layout SemiAnalysis publishes as
[cc-traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
(Apache-2.0), one JSON trace per line. Each trace is one Claude Code
session. The prompts, code and tool payloads are removed; what remains is,
per model request:

| Field | Meaning |
|---|---|
| `t` | When the request reached SemiAnalysis's recording proxy, in seconds from the start of the session |
| `api_time` | How long the request took, in seconds |
| `out` | Output tokens |
| `hash_ids` | Ids of the prompt's 64-token blocks; equal ids within a trace mean equal content |
| `type` | `n` or `s` for a main-agent request; `subagent` for a group of one subagent's requests |

These definitions come from SemiAnalysis's conversion code
([`proxy_to_weka.py`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/datasets/proxy_to_weka.py)),
since the dataset card doesn't define the fields.

## Second input: TraceBench

[TraceBench Agentic](https://github.com/ParticleAI/tracebench) holds 5,000
coding-agent episodes and 122,793 requests from Particle's production
traffic on one free inference route over six weeks, in 25 time windows.
Read a window file with `--format tracebench`:

```sh
kvscope replay --format tracebench \
  --traces tracebench/data/window-018.json.gz \
  --endpoint http://127.0.0.1:8000 --model Qwen/Qwen3-8B --out harness.jsonl
```

Each episode starts at a user message, adds one assistant turn and its tool
results per request, and ends with a response that calls no tool (its
[dataset notes](https://github.com/ParticleAI/tracebench/blob/main/docs/DATASET.md)).
So every gap in an episode is a tool call, and the replay labels them all
`tool_pause`, with no cutoff. That makes it the check on the cutoff the
other workload needs. Across all 25 windows, the tool-call gaps are:

| p50 | p90 | p95 | p99 | longest |
|---|---|---|---|---|
| 2.6 s | 24 s | 55 s | 235 s | 29 min |

and the share of real tool calls a user-wait cutoff would mislabel as user
waits is 8.4% at 30 s, 4.7% at 60 s and 2.4% at 120 s.

How a window is replayed:

- **Prompts come from a prefix tree** shared by every episode in the window:
  a prompt is its node's path from the root, in 64-token blocks, plus a
  private tail of 0 to 63 tokens. All episodes in a window share one token
  seed, so a shared prefix (a system prompt, say) is the same tokens in
  every episode, and sharing across sessions is measured.
- **Episodes are replayed in order of their recorded start**, closed loop,
  `--concurrency` at a time. A turn's gap runs from the end of the previous
  turn, as in the trace.
- **What it lacks:** waits on the user (episodes are cut at each new user
  message), subagents (excluded from the episodes; TraceBench's separate 21
  parallel cases aren't read yet), and gaps over 30 minutes (filtered out).

`pod-setup.sh` downloads it and checks every window file against the
SHA-256 in TraceBench's manifest with its own code; it doesn't run
TraceBench's.

## Prompts

Each block id becomes a fixed run of 64 token ids, derived from the trace's
id and the block id, and prompts are sent to vLLM as token ids. Equal ids
give equal tokens and different ids different tokens, so vLLM sees the
prefix reuse the trace recorded. Output is forced to the recorded length
(`min_tokens`, `ignore_eos`).

The log records each prompt as a recipe (seed, block ids, token range) and
`merge` rebuilds the tokens, so a log of 100,000-token prompts stays small.

## Pauses

The traces record when each request started and how long it took, but not
what happened in between. A gap between two requests can be a tool running,
the user reading and typing, or both, and nothing in the trace says which.
The harness applies these rules:

1. **Every agent is its own session.** The main agent and each subagent get
   their own session id, and each agent's gaps are measured from its own
   previous request. (The traces' own `think_time` field measures from the
   last request of any agent, which makes a main-agent turn that follows
   subagents look shorter than its real pause.)
2. **A gap inside a subagent is a tool call.** Nobody types inside a
   subagent's loop.
3. **While subagents run, the main agent is in a tool call:** it is waiting
   on its Task tool. Subagents listed one after another in the trace ran
   side by side, and the call ends when the last of them finishes.
4. **Any other main-agent gap is a tool call if it is shorter than
   `--user-wait-after`** (default 60 seconds), **and a wait on the user
   otherwise.** This includes what is left of a gap after the subagents
   finish.

Rule 4 is a cutoff, not a measurement, so results should be reported at
more than one cutoff. The harness marks every pause it labelled by rule 4
with `"main":true` and its recorded length (`gap_us`), and
`merge --user-wait-after SECS` labels them again at another cutoff without
another GPU run:

```sh
for cut in 30 60 120; do
  kvscope merge --user-wait-after $cut --out run-$cut.jsonl engine-0.jsonl harness.jsonl
  kvscope analyze run-$cut.jsonl
done
```

The cutoff only moves tokens between `tool_pause` and `user_wait`. Their
sum, and every other cause, is the same at every cutoff.

Why a minute is a reasonable default, and not a fact: in Microsoft's traces
of GitHub Copilot agent sessions, 95% of gaps between model calls within a
turn are under 37 seconds, while gaps between turns have a median of 172
seconds ([classification.md](classification.md#why-user_wait-exists)). The
two ranges overlap, so any single cutoff mislabels some gaps.

## Replay

Replay is closed loop, as the recording was: each agent waits for its
previous response, then for the recorded gap, before sending its next
request. `--concurrency N` replays N sessions at once, taking the next trace
from the file when one ends; `--skip` and `--limit` pick which traces.

Gaps are replayed at their real length, which can be hours. Two options
change that, and both shorten exactly the pauses kvscope is meant to
measure:

- `--max-gap SECS` caps each gap. The replay reports how many it capped.
- `--pause-scale X` multiplies every gap by X. Some benchmarks compress time
  this way to keep clients busy; TraceBench, for example, divides recorded
  pauses by 50 ([Particle](https://particle.ai/blog/tracebench-agentic)).
  It exists so kvscope can measure what compression does to the causes of
  recompute (see [Results](results.md#real-time-against-compressed-time)),
  not for published runs.

The log's first record, `replay_meta`, holds the settings a run used, so a
capped or compressed run can always be told apart from a real-time one.

`--duration SECS` ends a run at a fixed time: the replay starts no new
requests after it, ends pauses in progress, and gives requests already
running up to `--drain` seconds (default 1800) to finish.

Each request may take up to `--request-timeout` seconds (default 1800),
counting the whole streamed response. With long prompts and several agents
on one GPU, requests can queue for many minutes: on an L40S with 4
cc-traces sessions, 8 of 154 requests hit an earlier 600-second limit. A
request that times out is logged with its reason and counted by `merge`. Cutting a run off at
its last request would miss those requests' timings and the evictions they
cause. The summary says how many requests, if any, were abandoned when the
drain time ran out.

Each request is streamed, and the log gets a `response` record after it with
its time to first token and its total time. The replay prints p50, p95 and
p99 of both. `merge` skips these records; they are there to join with the
cause of each request's recompute.

`--routing sticky` (the default) sends every request of a session to one
replica, assigning sessions to replicas round-robin in the order they
start, so the sessions running at the same time are spread evenly;
`--routing random` sends each request to a random replica, like a load
balancer that ignores the cache, to measure `wrong_replica`. (Before
December 28, 2026, sticky routing hashed the session id, which put runs of
four consecutive sessions on the same replica; Kevin Zimmerman found it on
a two-replica run.)

## What the replay can't reproduce

- **Sharing across sessions, in cc-traces.** (TraceBench keeps it.) Block ids are local to each trace, so two
  sessions with the same system prompt look unrelated. Real cross-session
  reuse is higher than the replay's.
- **Model output in the next prompt.** The model's reply is part of the next
  prompt, and vLLM would have cached it while decoding. The replay's
  synthetic next prompt has different tokens there, so those blocks count
  as `cold`. Outputs are short next to prompts (in the 256k variant of the
  dataset, about 860 output tokens per request on average, against about
  100,000 prompt tokens), so the effect is small, but it inflates `cold`
  slightly.
- **Very long sessions.** SemiAnalysis's sampling script can drop sessions
  lasting more than a few hours, and the dataset card doesn't say whether
  that filter was used, so the longest user waits may be under-represented.
- **Prompts past the model's context.** With `--max-model-len`, a longer
  prompt keeps its first blocks (where reuse happens) and drops the rest;
  the replay reports how many tokens it dropped.
- **The original model.** The sessions ran on Claude; the replay runs an open
  model, so prefill and decode times differ from the recording.

## Clock

Records are stamped with Unix time in microseconds, the clock vLLM stamps its
KV events with. Run the harness on the vLLM host, or on a host whose clock is
synchronized with it. Each prompt is stamped just before it is sent.
