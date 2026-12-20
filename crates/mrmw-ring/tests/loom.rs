// SPDX-License-Identifier: MIT OR Apache-2.0
//! Loom model checking of `push` / `read_at`.
//!
//! The stress test only sees the interleavings the OS happens to produce.
//! Loom runs each closure below under *every* thread interleaving (up to a
//! preemption bound) and every value a relaxed or acquire load is allowed
//! to return under the C11 memory model -- including the weak-memory
//! reorderings ARM can produce and x86 never does.
//!
//! Run:
//! ```sh
//! RUSTFLAGS="--cfg loom" cargo test -p mrmw-ring --no-default-features --release --test loom
//! ```
//!
//! What each test pins down:
//! * `racing_writers_never_tear_a_read` -- the seqlock re-check plus the two
//!   fences mean a successful read is never a mix of two pushes.
//! * `published_value_is_visible` -- if a reader sees the stable tag for
//!   `pos`, it sees the bytes written for `pos` (release/acquire pairing).
//! * `slot_position_only_moves_forward` -- a lapped (older) writer can never
//!   overwrite a newer entry; the CAS claim enforces this.
//!
//! Loom can't see fence/ordering bugs in this code (tokio-rs/loom#447), so
//! those are covered by Miri instead; see docs/verification.md.
#![cfg(loom)]

use loom::sync::Arc;
use loom::thread;
use mrmw_ring::{ReadError, RingBuffer};

/// Two words derived from `k`, so a read that mixes words from two pushes
/// fails `coherent`.
fn entry(k: u64) -> [u64; 2] {
    [k, !k]
}

fn coherent(v: [u64; 2]) -> bool {
    v[1] == !v[0]
}

/// Preemption bound 3 catches all the bugs we have mutation-tested for and
/// keeps each test to seconds. Override with LOOM_MAX_PREEMPTIONS.
fn model<F: Fn() + Sync + Send + 'static>(f: F) {
    let mut b = loom::model::Builder::new();
    if b.preemption_bound.is_none() {
        b.preemption_bound = Some(3);
    }
    b.check(f);
}

#[test]
fn racing_writers_never_tear_a_read() {
    model(|| {
        // One slot, so both writers collide on it.
        let ring: Arc<Box<RingBuffer<[u64; 2], 1>>> = Arc::new(RingBuffer::new_boxed());
        let writers: Vec<_> = (1..=2u64)
            .map(|k| {
                let r = Arc::clone(&ring);
                thread::spawn(move || {
                    r.push(entry(k * 100));
                })
            })
            .collect();
        for pos in 0..2 {
            match ring.read_at(pos) {
                Ok(v) => {
                    assert!(coherent(v), "torn read at {pos}: {v:?}");
                    assert!(
                        v[0] == 100 || v[0] == 200,
                        "read a value nobody wrote: {v:?}"
                    );
                }
                Err(ReadError::NotYetWritten | ReadError::Evicted | ReadError::Contended) => {}
            }
        }
        for w in writers {
            w.join().unwrap();
        }
    });
}

#[test]
fn published_value_is_visible() {
    model(|| {
        let ring: Arc<Box<RingBuffer<[u64; 2], 2>>> = Arc::new(RingBuffer::new_boxed());
        let w = {
            let r = Arc::clone(&ring);
            thread::spawn(move || {
                r.push(entry(7));
            })
        };
        // The reader saw tag == stable(0), so it must see entry(7) exactly.
        if let Ok(v) = ring.read_at(0) {
            assert_eq!(v, entry(7), "saw the stable tag but not the data");
        }
        w.join().unwrap();
        // After join everything is visible.
        assert_eq!(ring.read_at(0), Ok(entry(7)));
    });
}

#[test]
fn slot_position_only_moves_forward() {
    model(|| {
        let ring: Arc<Box<RingBuffer<u64, 1>>> = Arc::new(RingBuffer::new_boxed());
        let writers: Vec<_> = (0..2u64)
            .map(|_| {
                let r = Arc::clone(&ring);
                thread::spawn(move || r.push(0xAB))
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        // Positions 0 and 1 both map to the single slot. Whatever order the
        // writers ran in, the slot must end up holding position 1.
        assert_eq!(ring.read_at(1), Ok(0xAB), "newer entry was overwritten");
        assert_eq!(ring.read_at(0), Err(ReadError::Evicted));
    });
}
