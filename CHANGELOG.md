# Changelog

## Unreleased

- `kvscope analyze` reports **recomputed** tokens (computed minus `cold`:
  tokens that were cached once and lost) beside computed ones.
- Results and README: the figures called "recomputed" counted all computed
  tokens, including new ones. Both are now shown. With 4 agents on the H100,
  0.1% of prompt tokens were recomputed, not 5%; with 12, 44% (not 50%);
  with 20, 85% (not 92%). No cause figure changes.

## 0.1.0 (December 29, 2026)

The first release: a tool that labels why vLLM recomputed prefill tokens,
with results on real agent workloads.

### What it does

- `kvscope listen-vllm` records vLLM's KV-cache events over ZMQ, recovering
  gaps from vLLM's replay socket. Handles hybrid models by modelling their
  first full-attention cache group.
- `kvscope replay` replays recorded agent sessions (SemiAnalysis cc-traces,
  Particle's TraceBench) against vLLM's completions API with their real
  pauses, across one or more replicas, logging each request's timing.
  `--pause-scale` compresses pauses, to compare with benchmarks that do.
- `kvscope merge` joins the engine's events and the harness's log into one
  trace, placing each request where vLLM admitted it.
- `kvscope analyze` labels every computed prompt token with one cause:
  `cold`, `wrong_replica`, `tool_pause`, `user_wait` or `capacity`.
- `kvscope simulate` estimates what a CPU-memory or SSD tier under the GPU
  cache would have recovered on a recorded run.
- `kvscope calibrate` measures prefill speed by prompt length.
- `scripts/pod-setup.sh` and `scripts/pod-run.sh` set up and run all of this
  on a rented GPU, including vLLM's own CPU offload (`OFFLOAD_GB`) and
  vLLM's counters before and after each run.

### How it is checked

- The classification rules are specified in Lean, with proofs that every
  token gets exactly one cause and that totals are conserved, and a
  differential test runs the Rust classifier against the Lean one.
- The shared-memory ring underneath is checked with Loom and Miri.
- kvscope's cache hits match vLLM's own counters to within 0.6% on a run
  where both were recorded, and its hit rate is within a point of vLLM's on
  seven more runs.

### Results

See [docs/results.md](docs/results.md). On an H100 with Qwen3-8B, the GPU
recomputed 5% of prompt tokens with 4 agents, 50% with 12 and 92% with 20,
mostly blocks evicted while requests waited in vLLM's queue or agents
waited on tools. vLLM's 64 GB CPU offload let the same GPU serve 16% more
tokens.

### Known limits

- vLLM only: SGLang, TensorRT-LLM and other engines aren't supported yet.
- Validated on standard attention models with one GPU per engine. On a
  hybrid model with two replicas, kvscope's hit rates are below vLLM's
  ([#19](https://github.com/ramanaj602/kvscope/issues/19)).
- Engines spread over several GPUs and production traffic are untested.
- The tier simulator was about 37% low against a real 64 GB CPU tier, at a
  size where the result is very sensitive; larger tiers are firmer.

### Run data

The release attaches the recorded files of every run in the results, so
each number can be recomputed with `kvscope merge` and `kvscope analyze`.

### Thanks

Kevin Zimmerman ran kvscope on a real two-replica vLLM setup, found the
sticky-routing bug and the hybrid-model mismatch (#19), and measured the
routing results.
