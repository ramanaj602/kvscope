// SPDX-License-Identifier: MIT OR Apache-2.0
//! The trace format: one JSON object per line, ordered by time.
//!
//! ```text
//! {"kind":"tool_start","t_us":1000,"session":7}
//! {"kind":"block_removed","t_us":1500,"replica":0,"blocks":[42]}
//! {"kind":"tool_end","t_us":2000,"session":7}
//! {"kind":"request","t_us":2100,"session":7,"replica":0,"blocks":[42,43],"block_size":16,"tail_tokens":5}
//! ```
//!
//! Times are microseconds on one clock shared by the engine and harness
//! adapters. Events with equal times are applied in file order, and that
//! order is what decides whether an eviction fell inside a tool call.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::io::{BufRead, Write};

/// Content hash of one full KV block, as reported by the engine.
pub type BlockHash = u64;
/// Engine replica (one vLLM instance).
pub type ReplicaId = u32;
/// Agent session (one conversation / agent loop).
pub type SessionId = u64;

/// One line of a kvscope trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event {
    /// The engine cached these full blocks on `replica`.
    BlockStored {
        t_us: u64,
        replica: ReplicaId,
        blocks: Vec<BlockHash>,
    },
    /// The engine evicted these blocks from `replica`.
    BlockRemoved {
        t_us: u64,
        replica: ReplicaId,
        blocks: Vec<BlockHash>,
    },
    /// The engine dropped its whole prefix cache on `replica`.
    AllBlocksCleared { t_us: u64, replica: ReplicaId },
    /// `session` started waiting on a tool call.
    ToolStart { t_us: u64, session: SessionId },
    /// `session`'s tool call returned.
    ToolEnd { t_us: u64, session: SessionId },
    /// `session` finished its turn and is waiting on its user. Added, with
    /// `UserWaitEnd`, after research on public agent traces showed that
    /// waits for the user are the longest pauses in real agent workloads
    /// (see `Cause::UserWait`).
    UserWaitStart { t_us: u64, session: SessionId },
    /// The user's next message for `session` arrived.
    UserWaitEnd { t_us: u64, session: SessionId },
    /// A prefill for `session` on `replica`. `blocks` are the hashes of the
    /// prompt's full blocks in order; `tail_tokens` (< `block_size`) is the
    /// partial last block, which engines never cache.
    Request {
        t_us: u64,
        session: SessionId,
        replica: ReplicaId,
        blocks: Vec<BlockHash>,
        block_size: u32,
        #[serde(default)]
        tail_tokens: u32,
    },
}

impl Event {
    /// The event's timestamp.
    pub fn t_us(&self) -> u64 {
        match *self {
            Event::BlockStored { t_us, .. }
            | Event::BlockRemoved { t_us, .. }
            | Event::AllBlocksCleared { t_us, .. }
            | Event::ToolStart { t_us, .. }
            | Event::ToolEnd { t_us, .. }
            | Event::UserWaitStart { t_us, .. }
            | Event::UserWaitEnd { t_us, .. }
            | Event::Request { t_us, .. } => t_us,
        }
    }
}

/// A trace that can't be classified.
#[derive(Debug)]
pub enum TraceError {
    /// A line isn't valid JSON for an [`Event`].
    Parse {
        line: usize,
        source: serde_json::Error,
    },
    /// Reading the input failed.
    Io(std::io::Error),
    /// Event `index` is earlier than the event before it.
    OutOfOrder {
        index: usize,
        t_us: u64,
        prev_t_us: u64,
    },
    /// `tool_start` or `user_wait_start` for a session already in a pause
    /// (of either kind).
    NestedPause { index: usize, session: SessionId },
    /// `tool_end` or `user_wait_end` for a session not in that kind of
    /// pause.
    UnmatchedPauseEnd {
        index: usize,
        session: SessionId,
        kind: crate::PauseKind,
    },
    /// `block_size` is 0 or `tail_tokens >= block_size`.
    BadRequestShape { index: usize },
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TraceError::Parse { line, source } => write!(f, "line {line}: {source}"),
            TraceError::Io(e) => write!(f, "reading trace: {e}"),
            TraceError::OutOfOrder {
                index,
                t_us,
                prev_t_us,
            } => write!(
                f,
                "event {index}: time {t_us} is before the previous event's {prev_t_us}"
            ),
            TraceError::NestedPause { index, session } => write!(
                f,
                "event {index}: session {session} started a pause while already in one"
            ),
            TraceError::UnmatchedPauseEnd {
                index,
                session,
                kind,
            } => {
                let what = match kind {
                    crate::PauseKind::Tool => "a tool call",
                    crate::PauseKind::User => "a user wait",
                };
                write!(
                    f,
                    "event {index}: session {session} ended {what} it was not in"
                )
            }
            TraceError::BadRequestShape { index } => write!(
                f,
                "event {index}: request needs block_size > 0 and tail_tokens < block_size"
            ),
        }
    }
}

impl std::error::Error for TraceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TraceError::Parse { source, .. } => Some(source),
            TraceError::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// Parse a JSON Lines trace. Blank lines are skipped. Ordering is checked
/// by the [`Classifier`](crate::Classifier), not here.
pub fn read_trace<R: BufRead>(input: R) -> impl Iterator<Item = Result<Event, TraceError>> {
    input
        .lines()
        .enumerate()
        .filter_map(|(i, line)| match line {
            Err(e) => Some(Err(TraceError::Io(e))),
            Ok(l) if l.trim().is_empty() => None,
            Ok(l) => Some(
                serde_json::from_str(&l).map_err(|source| TraceError::Parse {
                    line: i + 1,
                    source,
                }),
            ),
        })
}

/// Write events as JSON Lines.
pub fn write_trace<'a, W: Write>(
    mut out: W,
    events: impl IntoIterator<Item = &'a Event>,
) -> std::io::Result<()> {
    for e in events {
        serde_json::to_writer(&mut out, e)?;
        out.write_all(b"\n")?;
    }
    Ok(())
}
