# kvscope

**Why did that agent's prefill get recomputed?**

AI agents pause on every tool call, for seconds or minutes, and between turns
while their user reads and types, for minutes to hours. Inference engines
evict KV cache by recency, so a paused agent's cache is often thrown away
right before the agent comes back for it, and the whole prefix is computed
again. kvscope measures how often that happens, and why.

It reads vLLM's KV-cache events and an agent harness's pause events, and
labels every computed prefill token with one cause, separating new tokens
(`cold`) from ones that were cached once and lost (the rest):

| Cause | Meaning |
|---|---|
| `cold` | The prefix was never cached. |
| `wrong_replica` | Cached, but on a different replica than the one serving the request. |
| `tool_pause` | Evicted while its session was waiting on a tool call. |
| `user_wait` | Evicted while its session was waiting on its user (added after research on public agent traces). |
| `capacity` | Evicted under memory pressure while the session wasn't paused, including while its request waited in vLLM's queue. |

The point is to show how much juice is left to squeeze. Others have
noticed the problem, and several systems already fix parts of it, by
keeping a paused session's cache for a while, evicting by workflow,
prefetching, or routing by where blocks live. kvscope measures, on a given
deployment's own traffic, how much prefill is still being recomputed and
which kind of fix would recover it. [Related work](docs/related-work.md)
covers Continuum, KVFlow, TripleKV, NVIDIA Dynamo, llm-d and others.

On an H100 with Qwen3-8B, kvscope's hit rates match vLLM's own counters
(within 0.6% on the run where both were recorded). Packing agents onto the
GPU threw away most of the work: with 4 agents almost nothing was
recomputed, but with 12 agents 44% of prompt tokens were (work already done
once and lost) and with 20 agents 85%. The largest loss was
blocks evicted while requests waited in vLLM's queue; tool pauses cost 18%
of prompt work at 12 agents and 31% at 20, and replaying the same sessions
with pauses shrunk 50-fold hid about 95% of that. A real run with vLLM's
64 GB CPU offload served 16% more tokens in the same time. The runs are in
[Results](docs/results.md).

**Engines:** vLLM only. kvscope reads vLLM's KV-cache events; SGLang,
TensorRT-LLM and other engines aren't supported yet.

**What v0.1 is validated on:** vLLM 0.35 with standard attention models
(Qwen3-8B), one GPU per engine, replaying public agent traces. Not yet:
hybrid models such as Qwen3.5, where kvscope's hit rates don't yet match
vLLM's ([#19](https://github.com/ramanaj602/kvscope/issues/19)); engines
spread over several GPUs; and production traffic.

## How a run works

```sh
kvscope listen-vllm --replica 0 --endpoint tcp://127.0.0.1:5557 \
  --replay tcp://127.0.0.1:5558 --out engine-0.jsonl &
kvscope replay --traces cc-traces.jsonl --endpoint http://127.0.0.1:8000 \
  --model <model> --concurrency 12 --out harness.jsonl
kvscope merge --out run.jsonl engine-0.jsonl harness.jsonl
kvscope analyze run.jsonl
kvscope simulate run.jsonl --prefill prefill.csv
```

1. `listen-vllm` records each replica's KV-cache events. vLLM needs no code
   change, only its event publisher turned on.
2. `replay` is the agent harness. It replays two public agent workloads
   against vLLM, with their recorded prefix reuse and their real pause
   lengths, and logs each pause and each request's latency:
   [SemiAnalysis cc-traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
   (Claude Code sessions, with user waits and subagents) and
   [TraceBench](https://github.com/ParticleAI/tracebench) (5,000 production
   coding episodes, where every gap is a known tool call). Both are
   Apache-2.0.
3. `merge` lines the logs up in time and maps each prompt onto the blocks
   vLLM stored.
4. `analyze` reports hit tokens and computed tokens by cause, in total and
   per session.
5. `simulate` estimates what a CPU-memory or SSD tier under the GPU cache
   would have recovered on the same run, and what it would cost in latency
   and SSD writes ([Tier simulation](docs/simulation.md)).

The full walk-through is in [Running kvscope](docs/running.md). On a
rented GPU, `scripts/pod-setup.sh` and `scripts/pod-run.sh` do all of it.

## What makes the numbers trustworthy

- **Real pauses.** Replays keep the recorded gaps, which can be hours long.
  Some benchmarks compress time to keep the GPU busy; kvscope can replay
  that way too (`--pause-scale`), to measure what compression hides, and
  every log records which way it ran.
- **No hidden cutoff.** Public traces don't say whether a gap was a tool or
  the user, so the harness splits main-agent gaps at a cutoff, and `merge
  --user-wait-after` re-splits one run at any other cutoff. The cutoff only
  moves tokens between `tool_pause` and `user_wait`; their sum doesn't
  change. TraceBench, where every gap is a known tool call, measures how
  often a cutoff is wrong (4.7% of tool calls at 60 s).
  [The agent harness](docs/harness.md) lists what a replay can't reproduce.
- **One definition of a hit.** Hits and misses come from the engine's KV
  events, by kvscope's rules, not from the engine's own hit counter, whose
  definition varies between engines.
- **Proved rules.** The classifier is small, safe Rust. Its key properties
  are proved in Lean 4 for a model of the classifier, and the Rust code is
  checked against that model on random traces: every recomputed token gets
  exactly one cause, the per-cause counts add up to the total, and
  `tool_pause` and `user_wait` fire only when the eviction really happened
  during that kind of pause of that session. [Verification](docs/verification.md)
  covers that and the rest: Miri, Loom, mutation checks and property tests.

Documentation: [docs/](docs/README.md).

> **Status:** under active development toward v0.1.0 (December 31, 2026).
> Done: the classifier and its proofs, the vLLM listener, the agent harness,
> merge and analyze, all tested against a fake vLLM. Next: the first runs on
> rented GPUs ([Results](docs/results.md)) and an SSD-tier simulator.

## Repository layout

```
crates/mrmw-ring/   Lock-free multi-reader/multi-writer ring in shared memory
                    (the event log kvscope's components share)
crates/kvscope-core/  Trace format (JSON Lines) and the cause classifier;
                    safe Rust, checked against a naive reference by property tests
crates/kvscope/     The kvscope command: listen-vllm, replay (the agent harness),
                    merge, analyze
.github/workflows/  CI: fmt, clippy, tests on x86 Linux + ARM macOS, MSRV, Miri, Loom
proofs/             Lean 4 model of the classifier and its proofs
docs/               Overview, architecture, classification rules, trace format,
                    the agent harness, running, results, verification
scripts/            pod-setup.sh and pod-run.sh (runs on a rented GPU), a fake vLLM
                    to test them, trace tools, mutation-check.sh
```

## Build

```sh
cargo test --workspace --release
cargo run --release -p mrmw-ring --example shm_demo
RUSTFLAGS="--cfg loom" cargo test -p mrmw-ring --no-default-features --release --test loom
(cd proofs && lake build)          # needs elan: https://github.com/leanprover/elan
scripts/lean-diffcheck.sh 1000     # Rust vs Lean on random traces
```

## License

Copyright (c) 2026 Ramana Jonnala.

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.
