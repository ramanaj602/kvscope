//! mrmw-kvcache: a lock-free, multi-reader / multi-writer ring buffer that
//! lives in memory shared between processes.
//!
//! Written for someone who knows C well and is new to Rust: every Rust-only
//! idea has a `C:` comment next to it showing what you'd write in C.
//! See also the "Ring Buffer Internals" companion doc for diagrams.
//!
//! The big picture:
//!   * Writers claim a unique absolute position `pos` with one atomic add,
//!     then publish into slot `pos % N` seqlock-style (busy -> write -> stable).
//!   * Readers ask for a specific `pos` and copy the slot optimistically,
//!     re-checking afterwards that nobody wrote over it mid-copy.
//!   * Nothing inside the struct is a pointer -- only atomics and plain data --
//!     because each process maps the shared memory at a different address.
//!
//! Memory layout (identical to the C struct you'd write):
//!
//! ```text
//!   offset 0   write_cursor   8 bytes   (_Atomic uint64_t)
//!   offset 8   _pad0         56 bytes   (keeps the cursor alone on its cache line)
//!   offset 64  slots[N]      N * align_up(8 + sizeof(T), 64) bytes
//! ```
//!
//! The tag word (one per slot):
//!
//! ```text
//!   tag == pos*2       stable: slot holds position `pos`, safe to read
//!   tag == pos*2 + 1   busy:   a writer is mid-publish, readers back off
//!   tag == EMPTY_TAG   never written since init
//! ```

// Every `unsafe` operation must sit inside an explicit `unsafe { }` block,
// even inside an `unsafe fn`. Makes the dangerous lines easy to find.
#![deny(unsafe_op_in_unsafe_fn)]

// `use` = `#include`, except it imports specific names.
use std::mem::MaybeUninit;

/// Atomics, fences and spin hints. Normally these are `std`'s; under
/// `RUSTFLAGS="--cfg loom"` they are Loom's, so the model checker sees
/// every synchronizing operation. See `tests/loom.rs`.
mod sync {
    #[cfg(loom)]
    pub(crate) use loom::hint::spin_loop;
    #[cfg(loom)]
    pub(crate) use loom::sync::atomic::{fence, AtomicU64, Ordering};
    #[cfg(not(loom))]
    pub(crate) use std::hint::spin_loop;
    #[cfg(not(loom))]
    pub(crate) use std::sync::atomic::{fence, AtomicU64, AtomicU8, Ordering};
}
use sync::{fence, spin_loop, AtomicU64, Ordering};

/// Marker for values that may live in a ring slot: plain bytes with no
/// padding, safe to copy word by word.
///
/// The payload is copied with relaxed *atomic* loads and stores, 8 bytes at
/// a time. That keeps the optimistic read free of data races in Rust's (and
/// C11's) formal memory model, so Miri accepts it. Atomic integer accesses
/// may not touch uninitialized bytes, so `T` must have no padding.
///
/// C: a struct you could `memcpy` into a `uint64_t[]` and back with no
/// holes, e.g. `struct { uint64_t key; uint8_t val[48]; }`.
///
/// # Safety
/// Implementors promise that every byte of `T` is initialized (no padding,
/// no `MaybeUninit` fields) and that `T` holds no references or pointers
/// that must stay valid across processes.
pub unsafe trait Plain: Copy + Send + 'static {}

macro_rules! impl_plain {
    ($($t:ty),*) => { $(
        // SAFETY: primitive integers and floats have no padding.
        unsafe impl Plain for $t {}
    )* };
}
impl_plain!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64);
// SAFETY: an array of padding-free elements has no padding.
unsafe impl<T: Plain, const K: usize> Plain for [T; K] {}

/// Store `src` into `dst` as relaxed atomic words (8 bytes, then single
/// bytes for any tail).
///
/// # Safety
/// `dst` must be valid for `size_of::<T>()` bytes, 8-byte aligned, and only
/// ever accessed through these two helpers while shared.
#[cfg(not(loom))]
#[inline]
unsafe fn atomic_store_value<T: Plain>(dst: *mut MaybeUninit<T>, src: &T) {
    let n = std::mem::size_of::<T>();
    let d = dst as *mut u8;
    let s = src as *const T as *const u8;
    debug_assert!(d.cast::<u64>().is_aligned());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `src` is `Plain`, so all bytes are initialized; `i + 8 <= n`
        // keeps both accesses in bounds; `d + i` is 8-aligned and shared
        // only through atomics.
        unsafe {
            let w = (s.add(i) as *const u64).read_unaligned();
            sync::AtomicU64::from_ptr(d.add(i) as *mut u64).store(w, Ordering::Relaxed);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: in bounds, initialized, shared only through atomics.
        unsafe { sync::AtomicU8::from_ptr(d.add(i)).store(*s.add(i), Ordering::Relaxed) };
        i += 1;
    }
}

/// Load a possibly torn copy of the value at `src` with relaxed atomics.
/// The result stays `MaybeUninit` until the caller has validated the tag.
///
/// # Safety
/// Same layout requirements as [`atomic_store_value`].
#[cfg(not(loom))]
#[inline]
unsafe fn atomic_load_value<T: Plain>(src: *const MaybeUninit<T>) -> MaybeUninit<T> {
    let n = std::mem::size_of::<T>();
    let s = src as *mut u8; // atomics need *mut; the memory is in an UnsafeCell
    let mut out = MaybeUninit::<T>::uninit();
    let o = out.as_mut_ptr() as *mut u8;
    debug_assert!(s.cast::<u64>().is_aligned());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: in bounds, 8-aligned, shared only through atomics; `o` is
        // our own local buffer.
        unsafe {
            let w = sync::AtomicU64::from_ptr(s.add(i) as *mut u64).load(Ordering::Relaxed);
            (o.add(i) as *mut u64).write_unaligned(w);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: as above, one byte at a time.
        unsafe {
            o.add(i)
                .write(sync::AtomicU8::from_ptr(s.add(i)).load(Ordering::Relaxed))
        };
        i += 1;
    }
    out
}

/// A slot's value bytes.
///
/// Normal builds: the `T` itself, inline, accessed only through the
/// relaxed-atomic word copies above. `repr(transparent)` keeps the shared
/// memory layout exactly the C struct in the module docs.
#[cfg(not(loom))]
#[repr(transparent)]
struct Payload<T>(std::cell::UnsafeCell<MaybeUninit<T>>);

#[cfg(not(loom))]
impl<T: Plain> Payload<T> {
    /// # Safety
    /// Caller must hold the slot (tag is busy and ours).
    #[inline]
    unsafe fn store(&self, v: &T) {
        // SAFETY: the value field is in bounds, 8-byte aligned (it follows
        // the 8-byte tag in a repr(C), 64-aligned struct) and only ever
        // accessed through these atomic word copies.
        unsafe { atomic_store_value(self.0.get(), v) }
    }

    /// Possibly torn copy; validate the tag before `assume_init`.
    #[inline]
    fn load(&self) -> MaybeUninit<T> {
        // SAFETY: as in `store`; loads of `Plain` bytes are always defined.
        unsafe { atomic_load_value(self.0.get()) }
    }
}

/// Loom builds: Loom can't model atomics created from raw pointers, so the
/// payload is a boxed array of Loom `AtomicU64` words instead. Same
/// protocol, same orderings (relaxed word stores and loads); only the
/// storage differs. Loom then explores every way those relaxed words can
/// be observed, including reads that mix words from two different pushes.
#[cfg(loom)]
struct Payload<T> {
    words: Box<[AtomicU64]>,
    _t: std::marker::PhantomData<fn() -> T>,
}

#[cfg(loom)]
impl<T: Plain> Payload<T> {
    const WORDS: usize = std::mem::size_of::<T>().div_ceil(8);

    fn new() -> Self {
        Payload {
            words: (0..Self::WORDS).map(|_| AtomicU64::new(0)).collect(),
            _t: std::marker::PhantomData,
        }
    }

    /// # Safety
    /// Same contract as the non-Loom version (kept `unsafe` so call sites
    /// are identical).
    unsafe fn store(&self, v: &T) {
        let mut buf = vec![0u64; Self::WORDS];
        // SAFETY: `buf` holds at least size_of::<T>() bytes; `T: Plain` so
        // every source byte is initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(
                v as *const T as *const u8,
                buf.as_mut_ptr() as *mut u8,
                std::mem::size_of::<T>(),
            )
        };
        for (w, x) in self.words.iter().zip(buf) {
            w.store(x, Ordering::Relaxed);
        }
    }

    fn load(&self) -> MaybeUninit<T> {
        let buf: Vec<u64> = self
            .words
            .iter()
            .map(|w| w.load(Ordering::Relaxed))
            .collect();
        let mut out = MaybeUninit::<T>::uninit();
        // SAFETY: `buf` holds at least size_of::<T>() bytes; `out` is ours.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr() as *const u8,
                out.as_mut_ptr() as *mut u8,
                std::mem::size_of::<T>(),
            )
        };
        out
    }
}

// The shm_open/mmap wrapper lives in src/shm.rs. It is only compiled on
// Unix and only when the "shm" feature is on (it is by default).
// C: #if defined(__unix__) && defined(FEATURE_SHM)  #include "shm.h"  #endif
#[cfg(all(unix, feature = "shm", not(loom)))]
pub mod shm;

/// Tag value of a slot that has never been written: 0xFFFF_FFFF_FFFF_FFFE.
///
/// It is even (bit 0 clear), so writers don't mistake it for "busy".
/// Without it, a fresh all-zero tag would read as "position 0, stable" and
/// `read_at(0)` would return garbage before anything was pushed.
/// C: #define EMPTY_TAG (~(uint64_t)1)
pub const EMPTY_TAG: u64 = !1;

/// How many optimistic read attempts before giving up with `Contended`.
/// Loom builds use 2 so the exhaustive search stays small; two attempts
/// still cover "first copy torn, retry succeeds".
pub const READ_RETRIES: u32 = if cfg!(loom) { 2 } else { 64 };

/// Why `read_at` could not return a value.
///
/// C: typedef enum { NOT_YET_WRITTEN, EVICTED, CONTENDED } read_error_t;
/// (`derive` asks the compiler to auto-generate printing (`Debug`),
/// copying (`Clone, Copy`) and `==` (`PartialEq, Eq`) for this type.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadError {
    /// Nobody has finished writing this position yet.
    NotYetWritten,
    /// The ring wrapped past this position; its slot now holds a newer one.
    Evicted,
    /// The slot kept changing under us for READ_RETRIES attempts.
    Contended,
}

/// One slot, exactly one cache line (or a multiple of one) in size.
///
/// C:
/// ```c
/// typedef struct __attribute__((aligned(64))) {
///     _Atomic uint64_t tag;
///     T                value;   /* may be garbage until tag says otherwise */
/// } slot_t;
/// ```
#[repr(C, align(64))]
pub struct Slot<T> {
    tag: AtomicU64,
    // Payload<T> wraps UnsafeCell<MaybeUninit<T>>:
    // UnsafeCell: "this field may be written through a shared pointer".
    //   C has no equivalent because C always allows that.
    // MaybeUninit<T>: "these bytes may not hold a valid T yet".
    //   C: union { T value; char raw[sizeof(T)]; }
    value: Payload<T>,
}

// Promise the compiler that a Slot may be used from many threads at once.
// It can't prove that itself because of the UnsafeCell; the tag protocol is
// what actually makes it safe. In C you'd never write this line -- C assumes
// everything is shareable and leaves the correctness to you.
//
// `T: Plain` limits T to plain-old-data that can move between threads:
// no destructors, no owned heap memory. (It does NOT forbid raw pointers
// inside T -- for cross-process use, keep pointers out of T yourself.)
// SAFETY: concurrent access to `value` is mediated by the tag protocol and only uses atomic word accesses.
unsafe impl<T: Plain> Sync for Slot<T> {}

/// The shared ring. `N` (number of slots) must be a power of two.
///
/// `RingBuffer<T, N>` is a generic: the compiler stamps out a separate
/// struct + functions for each (T, N) you actually use, like a C++ template
/// or a C macro that generates `ring_kv_1024_t`.
///
/// C:
/// ```c
/// typedef struct {
///     _Atomic uint64_t write_cursor;
///     char             _pad0[56];
///     slot_t           slots[N];
/// } ring_t;
/// ```
#[repr(C)]
pub struct RingBuffer<T, const N: usize> {
    write_cursor: AtomicU64,
    _pad0: [u8; 56],
    slots: [Slot<T>; N],
}

// `impl` block = the functions that operate on RingBuffer.
// `&self` is the `ring_t *r` first argument C would take explicitly.
impl<T: Plain, const N: usize> RingBuffer<T, N> {
    /// N - 1, used as `pos & MASK` instead of `pos % N`.
    /// The assert runs at COMPILE time: a non-power-of-two N won't build.
    /// C: _Static_assert((N & (N - 1)) == 0, "N must be a power of two");
    pub const MASK: u64 = {
        assert!(N.is_power_of_two(), "RingBuffer N must be a power of two");
        N as u64 - 1
    };

    /// Total size in bytes. This is what you pass to ftruncate() and mmap().
    /// C: sizeof(ring_t)
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Initialize a ring in raw memory (e.g. fresh from mmap).
    ///
    /// C equivalent:
    /// ```c
    /// void init_in_place(ring_t *p) {
    ///     atomic_init(&p->write_cursor, 0);
    ///     memset(p->_pad0, 0, sizeof p->_pad0);
    ///     for (size_t i = 0; i < N; i++)
    ///         atomic_init(&p->slots[i].tag, EMPTY_TAG);
    ///     /* slot values intentionally left uninitialized */
    /// }
    /// ```
    ///
    /// # Safety
    /// `p` must point to at least `SIZE` writable bytes, aligned to 64,
    /// and nobody else may touch that memory until this returns.
    /// (An `unsafe fn` is one whose caller must uphold rules the compiler
    /// can't check -- i.e. a normal C function.)
    #[cfg(not(loom))]
    pub unsafe fn init_in_place(p: *mut Self) {
        let _ = Self::MASK; // forces the power-of-two check above

        // `std::ptr::addr_of_mut!((*p).field)` = `&p->field` in C.
        // We use it (instead of a normal reference) because the struct isn't
        // valid yet, and Rust forbids references to invalid data.
        // `.write(x)` = plain store through the pointer: `*ptr = x;`
        // SAFETY: the caller guarantees `p` is valid, aligned and exclusive (see # Safety); addr_of_mut! avoids references to uninitialized data.
        unsafe {
            std::ptr::addr_of_mut!((*p).write_cursor).write(AtomicU64::new(0));
            std::ptr::addr_of_mut!((*p)._pad0).write([0u8; 56]);

            // C: slot_t *slots = p->slots;
            let slots: *mut Slot<T> = std::ptr::addr_of_mut!((*p).slots) as *mut Slot<T>;
            let mut i: usize = 0;
            while i < N {
                let s: *mut Slot<T> = slots.add(i); // C: &slots[i]
                std::ptr::addr_of_mut!((*s).tag).write(AtomicU64::new(EMPTY_TAG));
                i += 1;
            }
        }
    }

    /// Allocate and initialize a ring on the heap (no shared memory).
    /// Same struct, same code paths -- used by the tests and for Miri.
    ///
    /// `Box<T>` is an owning pointer: C's `malloc` + automatic `free` when
    /// the Box goes out of scope.
    #[cfg(not(loom))]
    pub fn new_boxed() -> Box<Self> {
        // C: ring_t *p = aligned_alloc(64, sizeof(ring_t));
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `layout` is non-zero-sized; the null check handles allocation failure; init_in_place gets exclusive, aligned, SIZE-byte memory.
        unsafe {
            let p: *mut Self = std::alloc::alloc(layout) as *mut Self;
            if p.is_null() {
                std::alloc::handle_alloc_error(layout); // aborts, like a failed malloc check
            }
            Self::init_in_place(p);
            Box::from_raw(p) // hand ownership of `p` to a Box
        }
    }

    /// Loom build of [`new_boxed`](Self::new_boxed): same fields, built
    /// normally because Loom atomics can't live in raw memory. Must be
    /// called inside `loom::model`.
    #[cfg(loom)]
    pub fn new_boxed() -> Box<Self> {
        let _ = Self::MASK;
        Box::new(RingBuffer {
            write_cursor: AtomicU64::new(0),
            _pad0: [0u8; 56],
            slots: std::array::from_fn(|_| Slot {
                tag: AtomicU64::new(EMPTY_TAG),
                value: Payload::new(),
            }),
        })
    }

    /// Publish `value`. Returns the absolute position it was written to.
    ///
    /// C equivalent:
    /// ```c
    /// uint64_t push(ring_t *r, T value) {
    ///     uint64_t pos = atomic_fetch_add_explicit(&r->write_cursor, 1,
    ///                                              memory_order_relaxed);
    ///     slot_t *slot = &r->slots[pos & MASK];
    ///     /* CAS loop: stable-and-older -> busy(pos); see step (2) below */
    ///     if (!claim_slot(slot, pos)) return pos;   /* lapped: already evicted */
    ///     atomic_thread_fence(memory_order_release);
    ///     slot->value = value;
    ///     atomic_store_explicit(&slot->tag, pos*2, memory_order_release);
    ///     return pos;
    /// }
    /// ```
    pub fn push(&self, value: T) -> u64 {
        // (1) CLAIM: one atomic add gives every writer a unique `pos`.
        let pos: u64 = self.write_cursor.fetch_add(1, Ordering::Relaxed);
        // `self.slots[i]` is bounds-checked (it would panic, not corrupt
        // memory). `& MASK` keeps it in range, so the check never fires.
        let slot: &Slot<T> = &self.slots[(pos & Self::MASK) as usize];

        // (2) CLAIM THE SLOT: atomically flip its tag from "stable, older
        //     than us" to "busy, ours" with one compare-and-swap.
        //
        //     Why a CAS and not "wait until not busy, then store busy" (the
        //     original design)? Two reasons, both seen in the stress test:
        //       a) two writers that are N apart can both see "not busy" and
        //          both write the payload at once -> torn data;
        //       b) a writer descheduled between fetch_add and here can wake
        //          up after a NEWER writer (pos + N) published into this
        //          slot, and overwrite the newer entry with an older one.
        //     The CAS makes the check-and-mark one indivisible step, and the
        //     "older than us" test makes a slot's position only ever go up.
        //
        // C:
        //   for (;;) {
        //       uint64_t t = atomic_load_explicit(&slot->tag, memory_order_acquire);
        //       if (t & 1) { pause(); continue; }              /* busy */
        //       if (t != EMPTY_TAG && (t >> 1) > pos) return pos; /* lapped */
        //       if (atomic_compare_exchange_weak_explicit(&slot->tag, &t, pos*2 + 1,
        //               memory_order_acquire, memory_order_relaxed)) break;
        //   }
        loop {
            // `loop` = `for (;;)`
            let current: u64 = slot.tag.load(Ordering::Acquire);
            if current & 1 == 1 {
                spin_loop(); // C: _mm_pause() / ARM `yield`
                continue; // another writer is mid-publish on this slot
            }
            if current != EMPTY_TAG && (current >> 1) > pos {
                // A newer position already lives here: ours was overwritten
                // before we even wrote it, i.e. it's already evicted. Drop
                // the write; readers asking for `pos` will get Evicted.
                return pos;
            }
            // compare_exchange_weak(expected, new, ...) returns Ok if the tag
            // still equalled `current` and is now `pos*2 + 1` (busy, ours).
            // "weak" may fail spuriously; we just loop, exactly as in C.
            let swapped = slot.tag.compare_exchange_weak(
                current,
                pos * 2 + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            );
            if swapped.is_ok() {
                break; // the slot is ours and marked busy
            }
        }

        // (3) PUBLISH, seqlock-style: (busy, done above) -> write -> stable.

        // A release STORE only orders the writes *before* it. This fence
        // stops the CPU from making the value write below visible before the
        // busy mark above. Needed on ARM (your Mac); free on x86.
        fence(Ordering::Release);

        // C: for each 8-byte word w: atomic_store_explicit(&slot->value[w], ..., relaxed);
        // Word-sized relaxed atomics instead of a plain memcpy: a reader may
        // be copying this slot right now, and with plain stores that would be
        // a data race (UB) even though the reader throws the copy away.
        // SAFETY: the CAS above made the slot busy-and-ours.
        unsafe { slot.value.store(&value) };

        slot.tag.store(pos * 2, Ordering::Release); // mark stable
        pos // no `return` needed: the last expression is the return value
    }

    /// Read the value at absolute position `pos` without ever blocking.
    ///
    /// `Result<T, ReadError>` is a tagged union: either `Ok(value)` or
    /// `Err(reason)`. The compiler forces the caller to check which one it
    /// got before using the value.
    /// C: `read_error_t read_at(ring_t *r, uint64_t pos, T *out);`
    ///
    /// C equivalent:
    /// ```c
    /// for (int i = 0; i < 64; i++) {
    ///     uint64_t t1 = atomic_load_explicit(&slot->tag, memory_order_acquire);
    ///     if (t1 & 1) continue;                         /* busy */
    ///     if (t1 == EMPTY_TAG) return NOT_YET_WRITTEN;
    ///     if ((t1 >> 1) != pos)
    ///         return (t1 >> 1) < pos ? NOT_YET_WRITTEN : EVICTED;
    ///     T tmp = slot->value;                          /* optimistic copy */
    ///     atomic_thread_fence(memory_order_acquire);
    ///     uint64_t t2 = atomic_load_explicit(&slot->tag, memory_order_acquire);
    ///     if (t1 == t2) { *out = tmp; return OK; }
    /// }
    /// return CONTENDED;
    /// ```
    pub fn read_at(&self, pos: u64) -> Result<T, ReadError> {
        let slot: &Slot<T> = &self.slots[(pos & Self::MASK) as usize];

        // Bounded retry: lock-free, not wait-free. One reader can be forced
        // to retry, but some writer is always completing, so the system as
        // a whole always makes progress.
        let mut attempt: u32 = 0;
        while attempt < READ_RETRIES {
            attempt += 1;

            let t1: u64 = slot.tag.load(Ordering::Acquire);
            if t1 & 1 == 1 {
                spin_loop();
                continue; // writer mid-publish, try again
            }
            if t1 == EMPTY_TAG {
                return Err(ReadError::NotYetWritten);
            }

            let slot_pos: u64 = t1 >> 1;
            if slot_pos != pos {
                // The tag says which position the slot holds, so we know
                // which kind of miss this is.
                if slot_pos < pos {
                    return Err(ReadError::NotYetWritten);
                } else {
                    return Err(ReadError::Evicted);
                }
            }

            // Optimistic copy, no lock held, as relaxed atomic words. It may
            // be torn, so it stays MaybeUninit until the re-check passes.
            // C: T value = slot->value;   (word by word, relaxed)
            let value: MaybeUninit<T> = slot.value.load();

            // An acquire LOAD only orders what comes *after* it. This fence
            // keeps the copy above from being moved below the re-check.
            fence(Ordering::Acquire);

            // If the tag didn't move, nothing wrote over us mid-copy, so
            // `value` is coherent. If it moved, throw the copy away.
            let t2: u64 = slot.tag.load(Ordering::Acquire);
            if t1 == t2 {
                // SAFETY: the tag was stable and unchanged across the copy,
                // so these bytes are exactly the ones the writer of `pos`
                // stored from a valid, fully initialized `T`.
                return Ok(unsafe { value.assume_init() });
            }
        }
        Err(ReadError::Contended)
    }

    /// The next position a writer will claim (= number of pushes started).
    pub fn write_cursor(&self) -> u64 {
        self.write_cursor.load(Ordering::Acquire)
    }
}

// Unit tests. `#[cfg(test)]` = only compiled by `cargo test`.
// C: #ifdef UNIT_TEST ... #endif
#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_doc() {
        type R = RingBuffer<u64, 8>;
        // C: offsetof(ring_t, write_cursor) == 0, etc.
        assert_eq!(std::mem::offset_of!(R, write_cursor), 0);
        assert_eq!(std::mem::offset_of!(R, slots), 64);
        assert_eq!(std::mem::size_of::<Slot<u64>>(), 64);
        assert_eq!(std::mem::align_of::<R>(), 64);
        assert_eq!(R::SIZE, 64 + 8 * 64);

        // A 100-byte value: align_up(8 + 100, 64) = 128 bytes per slot.
        assert_eq!(std::mem::size_of::<Slot<[u8; 100]>>(), 128);
        assert_eq!(RingBuffer::<[u8; 100], 4>::SIZE, 64 + 4 * 128);
    }

    #[test]
    fn fresh_ring_reports_not_yet_written() {
        let r = RingBuffer::<u64, 4>::new_boxed();
        for pos in 0..8 {
            assert_eq!(r.read_at(pos), Err(ReadError::NotYetWritten));
        }
    }

    #[test]
    fn push_then_read() {
        let r = RingBuffer::<u64, 4>::new_boxed();
        for i in 0..4 {
            assert_eq!(r.push(i * 10), i);
        }
        for i in 0..4 {
            assert_eq!(r.read_at(i), Ok(i * 10));
        }
        assert_eq!(r.read_at(4), Err(ReadError::NotYetWritten));
        assert_eq!(r.write_cursor(), 4);
    }

    #[test]
    fn wraparound_evicts() {
        let r = RingBuffer::<u64, 4>::new_boxed();
        for i in 0..6 {
            r.push(i);
        }
        // 6 pushes into 4 slots: positions 0 and 1 were overwritten.
        assert_eq!(r.read_at(0), Err(ReadError::Evicted));
        assert_eq!(r.read_at(1), Err(ReadError::Evicted));
        for i in 2..6 {
            assert_eq!(r.read_at(i), Ok(i));
        }
        assert_eq!(r.read_at(6), Err(ReadError::NotYetWritten));
    }
}

#[cfg(all(test, not(loom)))]
mod plain_tests {
    use super::*;

    #[test]
    fn odd_sized_values_round_trip() {
        // 13 bytes: one 8-byte word plus a 5-byte tail.
        let r = RingBuffer::<[u8; 13], 4>::new_boxed();
        let v: [u8; 13] = std::array::from_fn(|i| i as u8 * 7);
        let pos = r.push(v);
        assert_eq!(r.read_at(pos), Ok(v));
    }

    #[test]
    fn wide_aligned_values_round_trip() {
        // u128 has 16-byte alignment, so the value sits at offset 16.
        let r = RingBuffer::<[u128; 3], 2>::new_boxed();
        let v = [u128::MAX, 0x0123_4567_89ab_cdef, 42];
        let pos = r.push(v);
        assert_eq!(r.read_at(pos), Ok(v));
    }
}

#[cfg(all(test, not(loom)))]
mod concurrent_tests {
    use super::*;
    use std::sync::Arc;

    /// Two writers and one reader racing on a 4-slot ring. Small enough to
    /// run under Miri, which checks every access for data races; natively it
    /// is a quick smoke test. Each value is `[k, !k, k ^ 0x5a5a]` so a torn
    /// read (words from two different pushes) is detectable.
    #[test]
    fn racing_writers_and_reader_never_tear() {
        const PUSHES: u64 = if cfg!(miri) { 40 } else { 20_000 };
        let ring: Arc<RingBuffer<[u64; 3], 4>> = Arc::from(RingBuffer::new_boxed());
        let writers: Vec<_> = (0..2u64)
            .map(|w| {
                let r = Arc::clone(&ring);
                std::thread::spawn(move || {
                    for i in 0..PUSHES {
                        let k = (w << 32) | i;
                        r.push([k, !k, k ^ 0x5a5a]);
                    }
                })
            })
            .collect();
        let reader = {
            let r = Arc::clone(&ring);
            std::thread::spawn(move || {
                let mut ok = 0u64;
                while r.write_cursor() < 2 * PUSHES {
                    let newest = r.write_cursor().saturating_sub(1);
                    if let Ok([k, nk, x]) = r.read_at(newest) {
                        assert_eq!(nk, !k, "torn read");
                        assert_eq!(x, k ^ 0x5a5a, "torn read");
                        ok += 1;
                    }
                }
                ok
            })
        };
        for w in writers {
            w.join().unwrap();
        }
        reader.join().unwrap();
    }
}
