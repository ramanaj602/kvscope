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
///    `tool_start` and before its `tool_end` in the event stream).
/// 4. [`UserWait`](Cause::UserWait): as `ToolPause`, but `S` was waiting on
///    its user (after its `user_wait_start` and before its
///    `user_wait_end`).
/// 5. [`Capacity`](Cause::Capacity): otherwise (evicted under general
///    pressure, or by a cache reset).
///
/// A session is in at most one pause at a time, so rules 3 and 4 never
/// both apply.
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
    /// Added after research on public agent traces, December 2026.
    ///
    /// Real agent sessions pause in two very different ways. Within a turn
    /// the agent waits on its own tool calls, which are mostly short:
    /// Microsoft's study of GitHub Copilot agent traces (3.2M users, 761M
    /// LLM calls, June 2026) reports a gap between consecutive LLM calls of
    /// P50 1.2 s and P95 37 s within a turn. Between turns the agent waits
    /// on its user: P50 172 s and P95 ~75 min. UW's TraceLab (~4,300
    /// sessions) reports a median human wait of ~1.4 min. The same
    /// Microsoft study finds prefix-cache hit rates fall from about 95% for
    /// gaps under 2 minutes to about 0-5% beyond 10 minutes.
    ///
    /// Without this cause, evictions during user waits were reported as
    /// `Capacity`, hiding the longest pauses in real workloads behind
    /// general memory pressure. See docs/classification.md for sources.
    UserWait,
    Capacity,
}

/// The two kinds of pause a session can be in. See [`Cause::UserWait`] for
/// why they are told apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PauseKind {
    /// Waiting on a tool call (`tool_start` .. `tool_end`).
    Tool,
    /// Waiting on the user (`user_wait_start` .. `user_wait_end`).
    User,
}

impl PauseKind {
    /// The cause given to a block evicted during this kind of pause.
    pub const fn cause(self) -> Cause {
        match self {
            PauseKind::Tool => Cause::ToolPause,
            PauseKind::User => Cause::UserWait,
        }
    }
}

impl Cause {
    /// All causes, in rule order.
    pub const ALL: [Cause; 5] = [
        Cause::Cold,
        Cause::WrongReplica,
        Cause::ToolPause,
        Cause::UserWait,
        Cause::Capacity,
    ];

    /// How many causes there are.
    pub const COUNT: usize = Cause::ALL.len();

    /// Index into a `[u64; Cause::COUNT]` per-cause array.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The name used in traces and reports.
    pub const fn name(self) -> &'static str {
        match self {
            Cause::Cold => "cold",
            Cause::WrongReplica => "wrong_replica",
            Cause::ToolPause => "tool_pause",
            Cause::UserWait => "user_wait",
            Cause::Capacity => "capacity",
        }
    }
}
