// SPDX-License-Identifier: MIT OR Apache-2.0
//! kvscope-core: why was that prefill recomputed?
//!
//! Feed the classifier a time-ordered stream of [`Event`]s: KV-cache events
//! from the inference engine (blocks stored and removed, per replica), tool
//! start and end events from the agent harness, and the prefill requests
//! themselves. For every request it reports how many prompt tokens were
//! served from cache and how many had to be computed, split by [`Cause`].
//!
//! The rules are in [`Cause`] and in the docs of [`Classifier`]. They are
//! deliberately simple enough to state in a few lines, because they are
//! also written down as a Lean 4 specification (see `proofs/`) and checked
//! against a naive, obviously-correct implementation ([`reference`]) by
//! property tests.
//!
//! No `unsafe` code in this crate.
#![forbid(unsafe_code)]

mod classify;
mod event;
pub mod reference;

pub use classify::{Classifier, RequestReport, Summary};
pub use event::{read_trace, write_trace, BlockHash, Event, ReplicaId, SessionId, TraceError};

use serde::{Deserialize, Serialize};

/// Why a prompt token had to be computed instead of read from cache.
///
/// Every computed token gets exactly one cause. For a block `b` needed by a
/// request from session `S` on replica `R` at time `t`, the first rule that
/// matches wins:
///
/// 1. [`Cold`](Cause::Cold): `b` was never stored on any replica before
///    `t`, or the tokens are a partial tail block (engines don't cache
///    those).
/// 2. [`WrongReplica`](Cause::WrongReplica): `b` is cached right now, but
///    on a replica other than `R`.
/// 3. [`ToolPause`](Cause::ToolPause): `b` is cached nowhere; its most
///    recent removal happened while `S` was in a tool call (after its
///    `ToolStart` and before its `ToolEnd` in the event stream).
/// 4. [`Capacity`](Cause::Capacity): otherwise (evicted under general
///    pressure, or by a cache reset).
///
/// Prefix caching only reuses a *contiguous* prefix: once one block misses,
/// every later block is recomputed even if it is still cached on `R`. Such
/// blocks take the cause of the first miss in the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    Cold,
    WrongReplica,
    ToolPause,
    Capacity,
}

impl Cause {
    /// All causes, in rule order.
    pub const ALL: [Cause; 4] = [
        Cause::Cold,
        Cause::WrongReplica,
        Cause::ToolPause,
        Cause::Capacity,
    ];

    /// Index into a `[u64; 4]` per-cause array.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The name used in traces and reports.
    pub const fn name(self) -> &'static str {
        match self {
            Cause::Cold => "cold",
            Cause::WrongReplica => "wrong_replica",
            Cause::ToolPause => "tool_pause",
            Cause::Capacity => "capacity",
        }
    }
}
