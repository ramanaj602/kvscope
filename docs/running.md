# Running kvscope

## Requirements

- Rust 1.89 or newer for the `kvscope` command (`rustup` recommended). The
  libraries alone (`mrmw-ring`, `kvscope-core`) build with Rust 1.80.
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

## Classify a trace from Rust

`kvscope-core` can also be used as a library:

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

A run is recorded as separate logs, then merged into one trace:

1. **Start vLLM with KV-cache events on.** No code change is needed in vLLM,
   only its event publisher configuration:

   ```sh
   vllm serve <model> --kv-events-config \
     '{"enable_kv_cache_events": true, "publisher": "zmq",
       "endpoint": "tcp://*:5557", "replay_endpoint": "tcp://*:5558"}'
   ```

   The replay endpoint lets kvscope recover events it missed, including those
   published before it connected (as many as vLLM's `buffer_steps` keeps).

2. **Start one listener per replica.**

   ```sh
   cargo build --release -p kvscope
   target/release/kvscope listen-vllm --replica 0 \
     --endpoint tcp://gpu-host:5557 --replay tcp://gpu-host:5558 \
     --out engine-0.jsonl
   ```

   It runs until Ctrl-C (or `--idle-exit-secs N`) and then prints what it
   saw, including any batches it could not recover.

3. **Run the agents.** `kvscope replay` replays recorded Claude Code
   sessions against vLLM and writes the [harness log](trace-format.md#harness-logs);
   [The agent harness](harness.md) explains how it turns the recorded gaps
   into tool calls and user waits.

   ```sh
   target/release/kvscope replay --traces cc-traces.jsonl \
     --endpoint http://gpu-host:8000 --model <model> \
     --max-model-len <vLLM's max-model-len> --concurrency 12 \
     --out harness.jsonl
   ```

   Another harness can write the log itself: tool and user-wait starts and
   ends, and each prompt's token ids. Stamp each prompt with the time the
   request is **sent**, before vLLM computes it. vLLM reports storing the
   prompt's blocks during its prefill; a prompt stamped at completion sorts
   after those stores and its own blocks look like cache hits.

   The hardware, model and settings behind the published numbers are in
   [Reproduce the published results](#reproduce-the-published-results).

4. **Merge** the engine logs and the harness log into one trace:

   ```sh
   target/release/kvscope merge --out run.jsonl engine-0.jsonl harness.jsonl
   ```

   Merge orders records by time and turns each prompt into a `request` by
   matching its tokens, block by block, against the blocks vLLM reported
   storing. Each request is placed where vLLM admitted it, which is when
   vLLM looks up the cache: just before vLLM first stored one of its blocks
   after it was sent, and no later than its first token. Under load that can
   be long after the harness sent it, and blocks evicted meanwhile are
   computed, not hits. `--at send` places requests where they were sent
   instead; the difference between the two is what the queue cost. `--user-wait-after SECS` re-splits the replay's main-agent
   pauses at another cutoff ([why](harness.md#pauses)).

The engine logs and the harness log are time-aligned by their timestamps,
so the listener and the harness should run on the same machine, or on
machines with synchronized clocks.

### What the vLLM listener models

kvscope models one prefix cache per replica: the GPU blocks of one
KV-cache group. For a hybrid model (attention plus Mamba or sliding-window
layers), vLLM reports several groups and names each one's kind; kvscope
models the first `full_attention` (or `mla_attention`) group and skips the
rest, whose hashes repeat the attention group's. Events about other tiers
(CPU or storage offload), stores with no block hashes, and events that can't
be decoded are skipped and counted, never fatal. The listener's summary
shows each group's kind and which one it modelled. Prompts are matched to blocks by their
tokens, so models whose block hashes also cover LoRA adapters, images or a
cache salt aren't supported yet; the listener counts such blocks.

## On a rented GPU

Two scripts do the whole thing on a fresh GPU pod (RunPod or any Linux
machine with an NVIDIA GPU). Everything goes under `/workspace` (`WORK` to
change it), which survives a stopped RunPod pod.

```sh
curl -sSfO https://raw.githubusercontent.com/ramanaj602/kvscope/main/scripts/pod-setup.sh
bash pod-setup.sh
```

`pod-setup.sh` installs Rust and builds kvscope, installs vLLM in a virtual
environment, downloads the cc-traces dataset, converts it to one trace per
line, and prints the traces' pause lengths, with a histogram in
`results/gaps.png`. It also fetches TraceBench, checks its files against
their published hashes, and prints its tool-call gaps. Check those against the published numbers before any
run counts. It's safe to run again; each step skips what's done.

`pod-run.sh` does one run: a fresh vLLM with KV events on, the listener, the
replay, then merge and analyze at user-wait cutoffs of 30, 60 and 120
seconds. Run it inside `tmux`, so a dropped SSH connection doesn't end it.

```sh
scripts/pod-run.sh calibrate                                # prefill and disk speed, ~15 min
scripts/pod-run.sh smoke                                    # ~15 min end-to-end check
scripts/pod-run.sh run c12 --concurrency 12                 # real time
scripts/pod-run.sh run c12-x50 --concurrency 12 --pause-scale 0.02
TRACE_FORMAT=tracebench TRACES=/workspace/tracebench/data/window-018.json.gz \
  scripts/pod-run.sh run tb18-c12 --concurrency 12
```

`calibrate` runs nothing else on the GPU. It sends prompts of 8,192 to
126,976 tokens one at a time, first cold (never seen, so the whole prefill
runs) and then warm (a cache hit), and writes the times to first token and
the prefill speed to `prefill.csv`. It then writes and reads back a 4 GiB
file on the volume (`DISK_TEST_MB` to change it) and records the speeds in
`disk.txt`. Together they tell the SSD-tier simulator whether loading a
session's cache back from disk beats recomputing it on that GPU. Replay
runs can't measure prefill speed cleanly, since their times include
queueing behind other agents.

Each run's folder, `results/<name>/`, holds the logs, the merged traces, a
report per cutoff (text and JSON), and `meta.txt`: what was run on what.
The model (`MODEL`, default Qwen/Qwen3-8B), context length
(`MAX_MODEL_LEN`, default 131072) and other settings are environment
variables, listed at the top of the script. Qwen3-8B is trained for
40,960 positions, so past that the script turns on YaRN rope scaling, Qwen's
documented way to stretch its context to 131,072 tokens; without it, long
prompts run off the model's position table and vLLM crashes. Other models
need their own `HF_OVERRIDES`, or a `MAX_MODEL_LEN` within their trained
length.

`OFFLOAD_GB=64` turns on vLLM's own CPU offload with 64 GB of pinned host
memory, after checking that the pod can spare it. Every run records vLLM's
counters before and after the replay; in `vllm-counts.txt` the `host` line
is the tokens vLLM read back from CPU memory instead of recomputing. kvscope
sees such a block as a new block on the GPU, like a recomputed one, so this
count is where an offload tier's saving shows. With `OFFLOAD_GB` set, the
run also writes `simulate.txt`: [`kvscope simulate`](simulation.md) on the
same run with the same tier, to set beside vLLM's count.

Without a GPU, `scripts/test-pod-scripts.sh` runs the same scripts against
`scripts/fake-vllm.py`, which speaks vLLM's HTTP API and KV-event stream
with a small simulated cache. CI runs it on every push.

## Analyze and report

```sh
target/release/kvscope analyze run.jsonl --per-session
```

```text
requests                   1
prompt tokens              5
  cache hits               2   40.0% of prompt
  computed                 3   60.0% of prompt
    new (cold)             1   20.0% of prompt (never cached: first time seen)
    recomputed             2   40.0% of prompt (cached before, then lost)
  by cause:
    cold                   1   33.3% of computed
      of which tail        1   33.3% of computed (partial last blocks; never cached)
    wrong_replica          0    0.0% of computed
    tool_pause             2   66.7% of computed
    user_wait              0    0.0% of computed
    capacity               0    0.0% of computed

session     requests    hit tokens  cold  wrong_replica  tool_pause  user_wait  capacity
7                  1             2     1              0           2          0         0
```

`recomputed` is computed minus `cold`: tokens the GPU had cached once and
had to compute again, the part a cache, tier or routing change can save.
Tokens are counted only when a request needs them, so a session that
pauses and never comes back adds nothing to it.

`of which tail` is the part of `cold` that is a request's partial last
block. Engines never cache a partial block, so these tokens are computed
on every request whatever kvscope's rules say; with large blocks (hybrid
models can use hundreds of tokens per block) they can be a large share of
`cold`.

`--json` prints the same numbers, total and per session, as JSON
(`tail_tokens` is the tail line).

## Reproduce the published results

Every number in [Results](results.md) comes from the steps below, on one
GPU, with nothing changed between runs but the arguments shown.

**What was used.** vLLM 0.35.0 serving Qwen/Qwen3-8B in bf16, with prefix
caching on (vLLM's default), `--gpu-memory-utilization 0.90`, a 131,072-token
context through YaRN rope scaling, and KV events on. The published H100 runs
used a RunPod H100 NVL (94 GB, a 472,064-token KV cache); the first runs used
an L40S (48 GB, 169,472 tokens). The traces are window 1 of TraceBench and the
SemiAnalysis cc-traces, as `pod-setup.sh` downloads them.

**Time and cost.** Setup takes 30–45 minutes, mostly downloading vLLM and the
model. Each TraceBench run takes about 2 hours 15 minutes and each cc-traces
run about 3 hours 15 minutes, including vLLM's start. All the H100 runs
together take about 17 GPU hours, around $55 at $3.19 an hour.

1. **Rent the machine.** An H100 NVL with a 100 GB volume at `/workspace`.
   A different GPU gives a different cache size, and the cache size decides
   how much is evicted: the results compare runs on the same GPU only.

2. **Set up**, in `tmux`:

   ```sh
   curl -sSfO https://raw.githubusercontent.com/ramanaj602/kvscope/main/scripts/pod-setup.sh
   KVSCOPE_REF=v0.1.0 bash pod-setup.sh
   ```

   Check the printed pause lengths: for TraceBench window 1, tool gaps of
   p50 2.6 s, p95 55 s and p99 235 s.

3. **Check the chain and calibrate:**

   ```sh
   S=/workspace/kvscope/scripts/pod-run.sh
   $S smoke
   DISK_TEST_DIR=/root $S calibrate
   ```

   `smoke` should end with `0 failed` and a report; `calibrate` writes the
   prefill speeds the simulator uses. On a network volume, `DISK_TEST_DIR`
   points the disk test at the pod's local disk.

4. **The runs.** Each command waits for the one before; check `meta.txt`
   in the first run's folder for `H100 NVL` and `472,064 tokens`.

   ```sh
   S=/workspace/kvscope/scripts/pod-run.sh
   TB="TRACE_FORMAT=tracebench TRACES=/workspace/tracebench/data/window-001.json.gz"
   env $TB $S run h100-tb01-c4  --concurrency 4  --duration 7200
   env $TB $S run h100-tb01-c12 --concurrency 12 --duration 7200
   env $TB $S run h100-tb01-c20 --concurrency 20 --duration 7200
   n=$(awk '/^sessions/ {print $2; exit}' /workspace/results/h100-tb01-c12/replay.txt)
   env $TB $S run h100-tb01-c12-x50 --concurrency 12 --pause-scale 0.02 --limit "$n"
   $S run h100-cc-c4  --concurrency 4  --max-gap 1800 --duration 7200
   $S run h100-cc-c12 --concurrency 12 --max-gap 1800 --duration 10800
   env $TB OFFLOAD_GB=64 $S run h100-tb01-c12-cpu64 --concurrency 12 --duration 7200
   ```

   The compressed run replays the same sessions the real-time 12-agent run
   got through, so its `--limit` is that run's session count. The last run
   turns on vLLM's CPU offload, to check the simulator.

5. **The tier simulation** runs on any machine with the results:

   ```sh
   kvscope simulate results/h100-tb01-c12/run-60.jsonl \
     --prefill results/calibrate-*/prefill.csv \
     --tier cpu-16:16:25:25 --tier cpu-64:64:25:25 --tier ssd-5:2000:5:3
   ```

**What to expect.** Runs replay real time against a live server, so a
rerun won't match to the token: request counts and shares move a little
with scheduling. The shape should hold: no tool-pause loss at 4 agents,
a large one at 12 and more at 20, and most of it hidden by compression.
Stop the pod between sessions; a stopped pod keeps `/workspace`.
