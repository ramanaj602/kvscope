# How mrmw-ring is checked

The ring is the one piece of kvscope with `unsafe` code and hand-written
memory orderings, so it gets several independent checks. Each one catches
things the others miss.

| Check | What it covers | Where |
|---|---|---|
| Unit + odd-layout tests | Basic behavior; values with tails and 16-byte alignment | `src/lib.rs` |
| Stress test, x86 and ARM | Real hardware, 8 writers × 200k pushes; ARM's weak memory model exposes reorderings x86 hides | `tests/stress.rs`, CI matrix |
| Multi-process demo | Two processes on one `shm_open` mapping | `examples/shm_demo.rs` |
| Miri | Every access checked for data races and UB, with weak-memory emulation | CI `miri` job |
| Loom | Every interleaving of 2 writers and a reader, up to 3 preemptions | `tests/loom.rs`, CI `loom` job |
| Mutation check | Breaks the code on purpose and requires a checker to fail | `scripts/mutation-check.sh` |

## Loom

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

### What Loom catches, and a limitation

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
