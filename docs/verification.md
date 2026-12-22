# Verification

kvscope has two kinds of code to check. The event log (`mrmw-ring`) has
`unsafe` code and hand-written memory orderings. The classifier
(`kvscope-core`) has no `unsafe` code, but its rules must be exactly right,
because every reported number depends on them.

## The event log: mrmw-ring

The ring gets several independent checks. Each one catches things the
others miss.

| Check | What it covers | Where |
|---|---|---|
| Unit + odd-layout tests | Basic behavior; values with tails and 16-byte alignment | `src/lib.rs` |
| Stress test, x86 and ARM | Real hardware, 8 writers × 200k pushes; ARM's weak memory model exposes reorderings x86 hides | `tests/stress.rs`, CI matrix |
| Multi-process demo | Two processes on one `shm_open` mapping | `examples/shm_demo.rs` |
| Miri | Every access checked for data races and UB, with weak-memory emulation | CI `miri` job |
| Loom | Every interleaving of 2 writers and a reader, up to 3 preemptions | `tests/loom.rs`, CI `loom` job |
| Mutation check | Breaks the code on purpose and requires a checker to fail | `scripts/mutation-check.sh` |

### Loom

```sh
RUSTFLAGS="--cfg loom" cargo test -p mrmw-ring --no-default-features --release --test loom
```

Under `cfg(loom)` the crate swaps `std`'s atomics, fences and spin hints for
Loom's (`mod sync` in `src/lib.rs`), and a slot's payload becomes a boxed
array of Loom `AtomicU64` words, because Loom can't model atomics made from
raw pointers. The protocol and every ordering are unchanged. Loom builds use
2 read retries instead of 64 to keep the search small.

The three tests check that a successful read is never torn, that a reader
who sees the stable tag also sees the data, and that a lapped writer never
overwrites a newer entry.

#### What Loom catches, and a limitation

Mutation results for Loom 0.7.3 (also checked against git master,
`d450c26`):

| Mutant | Loom | Miri (16 weak-memory seeds) |
|---|---|---|
| Claim with "wait until not busy, then store busy" instead of a CAS | caught | not run |
| Drop the "newer position already here" check | caught | not run |
| Remove the writer's `fence(Release)` | **missed** | caught (torn read) |
| Remove the reader's `fence(Acquire)` | **missed** | caught (torn read) |
| Publish the stable tag with `Relaxed` | **missed** | caught (torn read) |

CI gates on both columns: `scripts/mutation-check.sh loom` and
`scripts/mutation-check.sh miri` each first check that the unmutated code
passes, then fail if any of their mutants survives.

The misses are a Loom false negative, not evidence the fences are
unnecessary (reported upstream as
[tokio-rs/loom#447](https://github.com/tokio-rs/loom/issues/447)). Minimal reproduction: a writer that *loads* an atomic before a
CAS on it hides a stale read that the C11 model allows and that Loom
otherwise finds.

```rust
// Writer
f.load(Relaxed);                          // delete this line and Loom fails the assert
f.compare_exchange(9, 1, Relaxed, Relaxed).unwrap();
d.store(1, Relaxed);
f.store(2, Relaxed);
// Reader
if f.load(Acquire) == 2 { assert_eq!(d.load(Relaxed), 1); } // C11 allows d == 0
```

The ring's writer does exactly that (it loads the tag, then CASes it), so
Loom can't see ordering bugs here. Loom is used for what it does catch,
claim-protocol interleavings. Ordering bugs are caught by Miri's
weak-memory emulation (run with `-Zmiri-many-seeds=0..16`), backed up by
the ARM stress test.

## The classifier: kvscope-core

| Check | What it covers | Where |
|---|---|---|
| Scenario tests | One hand-written case per rule, plus trace I/O and every error | `tests/rules.rs` |
| Naive reference | The rules restated as a slow, obviously correct function of the whole history | `src/reference.rs` |
| Property tests | 2000 random traces: the classifier matches the reference, and every report satisfies partition, conservation, hits-are-a-prefix and `tool_pause` soundness | `tests/properties.rs` |
| Lean proofs | The same four properties, proved for every history and request | `proofs/KvScope/Proofs.lean` |
| Rust vs Lean | The Lean model compiled to an executable; it and the Rust classifier must give identical reports on 1000 random traces | `scripts/lean-diffcheck.sh` |

The random traces use few blocks, replicas and sessions, and frequent equal
timestamps, so collisions and edge cases come up often. They found one real
bug in the rules: an eviction and a `tool_start` with the same timestamp
were compared by time, which got their order wrong. "In a tool call" is
now decided by stream position (see [classification](classification.md)).

Mutating the classifier confirmed the property tests have teeth: every
mutant that changes behavior is caught. The two that survive are
equivalent (they compare positions that can never be equal).

### Lean proofs

`proofs/KvScope/Model.lean` states the rules in Lean, in the same
replay-the-history style as `reference.rs`. `proofs/KvScope/Proofs.lean`
proves, for every history and every request:

| Theorem | Statement |
|---|---|
| `classifyBlocks_length` | Exactly one outcome per block: a hit, or computed with one cause |
| `request_conservation` | Hit tokens plus computed tokens of all five causes equal blocks × block size + tail |
| `hits_are_prefix` | No hit comes after a computed block |
| `pause_sound` | For either kind of pause: a pause outcome means some block of the request was evicted, from a replica that held it, by an event while that session was in that kind of pause |
| `toolPause_sound`, `userWait_sound` | `pause_sound` for tool calls and for user waits (`user_wait` was added after research on public agent traces; see [classification](classification.md#why-user_wait-exists)) |

CI prints the axioms each theorem depends on and fails on `sorryAx`. They
use only `propext` and `Quot.sound`, Lean's standard axioms.

The proofs are about the Lean model, not the Rust code directly. The link
between them is the differential test: `proofs/Main.lean` compiles the model
into a program that reads traces, and `scripts/lean-diffcheck.sh` runs it and
the Rust classifier on the same 1000 random traces (about 7,800 requests,
with every cause represented) and requires identical output. The Lean model
ignores timestamps and uses only event order; the Rust classifier rejects
traces whose timestamps go backwards, so for valid traces the two read the
same events.

Build locally with [elan](https://github.com/leanprover/elan):

```sh
cd proofs && lake build
cd .. && scripts/lean-diffcheck.sh 1000
```
