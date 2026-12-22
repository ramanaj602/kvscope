// SPDX-License-Identifier: MIT OR Apache-2.0
//! A naive, obviously-correct statement of the rules in [`Cause`].
//!
//! [`classify_at`] looks at one request and recomputes everything it needs
//! by replaying the whole history before it, with no indexes and no
//! incremental state. It is quadratic and only meant as an executable
//! specification: property tests check that [`Classifier`](crate::Classifier)
//! agrees with it on random traces, and the Lean 4 model in `proofs/` states
//! the same rules.

use crate::event::{BlockHash, Event, ReplicaId, SessionId};
use crate::{Cause, PauseKind};

/// Is `b` held by `r` after applying `history`?
pub fn held(history: &[Event], r: ReplicaId, b: BlockHash) -> bool {
    let mut h = false;
    for e in history {
        match e {
            Event::BlockStored {
                replica, blocks, ..
            } if *replica == r && blocks.contains(&b) => h = true,
            Event::BlockRemoved {
                replica, blocks, ..
            } if *replica == r && blocks.contains(&b) => h = false,
            Event::AllBlocksCleared { replica, .. } if *replica == r => h = false,
            _ => {}
        }
    }
    h
}

/// Every replica named anywhere in `history`.
fn replicas(history: &[Event]) -> Vec<ReplicaId> {
    let mut v: Vec<ReplicaId> = history
        .iter()
        .filter_map(|e| match e {
            Event::BlockStored { replica, .. }
            | Event::BlockRemoved { replica, .. }
            | Event::AllBlocksCleared { replica, .. }
            | Event::Request { replica, .. } => Some(*replica),
            _ => None,
        })
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Index of the last event in `history` that took `b` away from a replica
/// that held it.
pub fn last_removal(history: &[Event], b: BlockHash) -> Option<usize> {
    let mut last = None;
    for (i, e) in history.iter().enumerate() {
        let r = match e {
            Event::BlockRemoved {
                replica, blocks, ..
            } if blocks.contains(&b) => *replica,
            Event::AllBlocksCleared { replica, .. } => *replica,
            _ => continue,
        };
        if held(&history[..i], r, b) {
            last = Some(i);
        }
    }
    last
}

/// Which kind of pause, if any, `s` is in after applying `history`: the
/// kind its most recent pause event started, or none if that event ended a
/// pause. (User waits were added after research on public agent traces;
/// see `Cause::UserWait`.)
pub fn paused(history: &[Event], s: SessionId) -> Option<PauseKind> {
    history
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::ToolStart { session, .. } if *session == s => Some(Some(PauseKind::Tool)),
            Event::UserWaitStart { session, .. } if *session == s => Some(Some(PauseKind::User)),
            Event::ToolEnd { session, .. } | Event::UserWaitEnd { session, .. }
                if *session == s =>
            {
                Some(None)
            }
            _ => None,
        })
        .flatten()
}

/// The cause for block `b`, needed by session `s` on replica `r`, given
/// that it can't be used from `r`'s cache.
pub fn miss_cause(history: &[Event], s: SessionId, r: ReplicaId, b: BlockHash) -> Cause {
    let ever = history
        .iter()
        .any(|e| matches!(e, Event::BlockStored { blocks, .. } if blocks.contains(&b)));
    if !ever {
        return Cause::Cold;
    }
    if replicas(history)
        .into_iter()
        .any(|r2| r2 != r && held(history, r2, b))
    {
        return Cause::WrongReplica;
    }
    match last_removal(history, b).and_then(|j| paused(&history[..j], s)) {
        Some(PauseKind::Tool) => Cause::ToolPause,
        Some(PauseKind::User) => Cause::UserWait,
        None => Cause::Capacity,
    }
}

/// Per-block outcome of the request at `history[i]`: `None` for a cache
/// hit, `Some(cause)` for a computed block. Panics if `history[i]` isn't a
/// request.
pub fn classify_at(history: &[Event], i: usize) -> Vec<Option<Cause>> {
    let Event::Request {
        session,
        replica,
        blocks,
        ..
    } = &history[i]
    else {
        panic!("event {i} is not a request");
    };
    let before = &history[..i];
    let mut out = Vec::with_capacity(blocks.len());
    let mut first_miss: Option<Cause> = None;
    for &b in blocks {
        let c = match first_miss {
            None if held(before, *replica, b) => None,
            None => Some(miss_cause(before, *session, *replica, b)),
            Some(fm) if held(before, *replica, b) => Some(fm),
            Some(_) => Some(miss_cause(before, *session, *replica, b)),
        };
        if first_miss.is_none() {
            first_miss = c;
        }
        out.push(c);
    }
    out
}
