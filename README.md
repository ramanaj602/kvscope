# kvscope

**Why did that agent's prefill get recomputed?**

AI agents pause for seconds or minutes on every tool call. Inference
engines evict KV cache by recency, so a paused agent's cache is often thrown
away right before the agent comes back for it, and the whole prefix gets
recomputed. kvscope measures how often that happens.

kvscope listens to vLLM's KV-cache events and to an agent harness's tool
and user-wait events, then labels every recomputed prefill token with a
cause:

| Cause | Meaning |
|---|---|
| `cold` | The prefix was never cached. |
| `tool_pause` | Evicted while its session was waiting on a tool call. |
| `user_wait` | Evicted while its session was waiting on its user (added after research on public agent traces). |
| `capacity` | Evicted under general memory pressure. |
| `wrong_replica` | Cached, but on a different replica than the one serving the request. |

The classifier is small, safe Rust. Its key properties are proved in Lean 4
for a model of the classifier, and the Rust code is checked against that
model on random traces: every recomputed token gets exactly one cause, the
per-cause counts add up to the total, and `tool_pause` and `user_wait` fire
only when the eviction really happened during that kind of pause of that
session.

Documentation: [docs/](docs/README.md).

> **Status:** under active development toward v0.1.0 (Dec 31, 2026).
> This README will be replaced by the full guide at release.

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
scripts/            mutation-check.sh
```

Coming next: published runs on rented GPUs, and an SSD-tier simulator.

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
