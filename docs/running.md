# Running kvscope

## Requirements

- Rust 1.80 or newer (`rustup` recommended)
- Linux or macOS. The shared-memory event log uses POSIX `shm_open`.
- For recorded runs (from v0.1.0): an NVIDIA GPU machine running vLLM.

## Build and test

```sh
git clone https://github.com/ramanaj602/kvscope
cd kvscope
cargo test --workspace --release
```

This runs every unit test, scenario test and property test, plus the ring's
stress test. The deeper checks CI runs are in [Verification](verification.md).

The ring has a two-process demo that writes and reads through shared
memory:

```sh
cargo run --release -p mrmw-ring --example shm_demo
```

## Classify a trace (library)

Until the command-line tool lands, `kvscope-core` is used as a library:

```rust
use kvscope_core::{read_trace, Classifier, Summary};
use std::{fs::File, io::BufReader};

let mut classifier = Classifier::new();
let mut summary = Summary::default();
for event in read_trace(BufReader::new(File::open("run.jsonl")?)) {
    if let Some(report) = classifier.observe(&event?)? {
        summary.add(&report);
    }
}
println!("{summary:?}");
```

## Record a run

> **Not yet written.** At v0.1.0 this section will cover starting vLLM with
> KV-cache events enabled, starting the agent harness, recording a trace,
> and the hardware and models used for the published results.

## Analyze and report

> **Not yet written.** At v0.1.0 this section will cover the `kvscope` command:
> analyzing a trace, the per-cause report, and per-session and per-replica
> breakdowns.

## Reproduce the published results

> **Not yet written.** At v0.1.0 this section will give step-by-step
> instructions to reproduce [Results](results.md) on a fresh GPU machine.
