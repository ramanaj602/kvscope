// SPDX-License-Identifier: MIT OR Apache-2.0
//! The streaming classifier.

use crate::event::{BlockHash, Event, ReplicaId, SessionId, TraceError};
use crate::{Cause, PauseKind};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// What happened to one prefill request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RequestReport {
    /// Index of the request in the event stream.
    pub index: usize,
    pub t_us: u64,
    pub session: SessionId,
    pub replica: ReplicaId,
    /// Tokens served from the prefix cache.
    pub hit_tokens: u64,
    /// Computed tokens per cause, indexed by [`Cause::index`].
    pub computed: [u64; Cause::COUNT],
    /// The partial last block: engines never cache it, so it is always
    /// computed. Already included in `computed` as `cold`; reported on its
    /// own because with large blocks it can be a big share of `cold`.
    pub tail_tokens: u64,
}

impl RequestReport {
    /// All prompt tokens in the request.
    pub fn total_tokens(&self) -> u64 {
        self.hit_tokens + self.computed_tokens()
    }

    /// Tokens that had to be computed, over all causes.
    pub fn computed_tokens(&self) -> u64 {
        self.computed.iter().sum()
    }

    /// Computed tokens with one cause.
    pub fn computed_for(&self, c: Cause) -> u64 {
        self.computed[c.index()]
    }

    /// Computed tokens that were cached before and had to be computed
    /// again: every cause but `cold`, whose tokens are new.
    pub fn recomputed_tokens(&self) -> u64 {
        self.computed_tokens() - self.computed[Cause::Cold.index()]
    }
}

/// Totals over many requests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Summary {
    pub requests: u64,
    pub hit_tokens: u64,
    pub computed: [u64; Cause::COUNT],
    /// Uncacheable tail tokens, a part of `cold` (see [`RequestReport::tail_tokens`]).
    pub tail_tokens: u64,
}

impl Summary {
    pub fn add(&mut self, r: &RequestReport) {
        self.requests += 1;
        self.hit_tokens += r.hit_tokens;
        self.tail_tokens += r.tail_tokens;
        for (s, c) in self.computed.iter_mut().zip(r.computed) {
            *s += c;
        }
    }

    pub fn computed_tokens(&self) -> u64 {
        self.computed.iter().sum()
    }

    /// Computed tokens that were cached before and had to be computed
    /// again: every cause but `cold` (see [`RequestReport::recomputed_tokens`]).
    pub fn recomputed_tokens(&self) -> u64 {
        self.computed_tokens() - self.computed[Cause::Cold.index()]
    }
}

/// Applies events in order and classifies each request (rules in
/// [`Cause`]).
///
/// Engine events are applied leniently, since engines can report a block
/// twice or remove one they no longer hold: storing a block already held is
/// a no-op, and removing one not held is a no-op (and is not an eviction).
/// Harness events are strict: a session is in at most one pause at a time
/// (a tool call or a user wait), and every end needs a start of the same
/// kind.
///
/// Cost: O(1) expected per block per event, plus O(log p) per computed
/// block for a session with `p` past pauses.
#[derive(Debug, Clone, Copy)]
struct Pause {
    start: usize,
    end: Option<usize>,
    kind: PauseKind,
}

#[derive(Debug, Default)]
pub struct Classifier {
    index: usize,
    last_t: u64,
    /// Blocks held by each replica.
    held: HashMap<ReplicaId, HashSet<BlockHash>>,
    /// How many replicas hold each block (absent = 0).
    holders: HashMap<BlockHash, u32>,
    /// Blocks ever stored on any replica.
    ever_stored: HashSet<BlockHash>,
    /// Event index of each block's most recent removal from any replica.
    last_removed: HashMap<BlockHash, usize>,
    /// Each session's pauses as [start, end) event-index intervals, in
    /// order, with their kind. User waits were added after research on
    /// public agent traces (see `Cause::UserWait`).
    pauses: HashMap<SessionId, Vec<Pause>>,
}

impl Classifier {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one event. Returns a report if it was a request.
    pub fn observe(&mut self, e: &Event) -> Result<Option<RequestReport>, TraceError> {
        let index = self.index;
        let t = e.t_us();
        if index > 0 && t < self.last_t {
            return Err(TraceError::OutOfOrder {
                index,
                t_us: t,
                prev_t_us: self.last_t,
            });
        }
        // Validate before mutating, so an error leaves the state unchanged.
        match e {
            Event::ToolStart { session, .. } | Event::UserWaitStart { session, .. }
                if self.open_pause(*session).is_some() =>
            {
                return Err(TraceError::NestedPause {
                    index,
                    session: *session,
                });
            }
            Event::ToolEnd { session, .. }
                if self.open_pause(*session) != Some(PauseKind::Tool) =>
            {
                return Err(TraceError::UnmatchedPauseEnd {
                    index,
                    session: *session,
                    kind: PauseKind::Tool,
                });
            }
            Event::UserWaitEnd { session, .. }
                if self.open_pause(*session) != Some(PauseKind::User) =>
            {
                return Err(TraceError::UnmatchedPauseEnd {
                    index,
                    session: *session,
                    kind: PauseKind::User,
                });
            }
            Event::Request {
                block_size,
                tail_tokens,
                ..
            } if *block_size == 0 || tail_tokens >= block_size => {
                return Err(TraceError::BadRequestShape { index });
            }
            _ => {}
        }
        self.index += 1;
        self.last_t = t;

        let report = match e {
            Event::BlockStored {
                replica, blocks, ..
            } => {
                for &b in blocks {
                    self.store(*replica, b);
                }
                None
            }
            Event::BlockRemoved {
                replica, blocks, ..
            } => {
                for &b in blocks {
                    self.remove(*replica, b, index);
                }
                None
            }
            Event::AllBlocksCleared { replica, .. } => {
                let all: Vec<BlockHash> = self
                    .held
                    .get(replica)
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                for b in all {
                    self.remove(*replica, b, index);
                }
                None
            }
            Event::ToolStart { session, .. } | Event::UserWaitStart { session, .. } => {
                let kind = if matches!(e, Event::ToolStart { .. }) {
                    PauseKind::Tool
                } else {
                    PauseKind::User
                };
                self.pauses.entry(*session).or_default().push(Pause {
                    start: index,
                    end: None,
                    kind,
                });
                None
            }
            Event::ToolEnd { session, .. } | Event::UserWaitEnd { session, .. } => {
                if let Some(last) = self.pauses.get_mut(session).and_then(|v| v.last_mut()) {
                    last.end = Some(index);
                }
                None
            }
            Event::Request {
                session,
                replica,
                blocks,
                block_size,
                tail_tokens,
                ..
            } => Some(self.classify(
                index,
                t,
                *session,
                *replica,
                blocks,
                *block_size,
                *tail_tokens,
            )),
        };
        Ok(report)
    }

    /// The kind of pause `s` is in right now, if any.
    fn open_pause(&self, s: SessionId) -> Option<PauseKind> {
        match self.pauses.get(&s).and_then(|v| v.last()) {
            Some(Pause {
                end: None, kind, ..
            }) => Some(*kind),
            _ => None,
        }
    }

    fn store(&mut self, r: ReplicaId, b: BlockHash) {
        if self.held.entry(r).or_default().insert(b) {
            *self.holders.entry(b).or_insert(0) += 1;
        }
        self.ever_stored.insert(b);
    }

    fn remove(&mut self, r: ReplicaId, b: BlockHash, at: usize) {
        let removed = self.held.get_mut(&r).is_some_and(|s| s.remove(&b));
        if removed {
            match self.holders.get_mut(&b) {
                Some(n) if *n > 1 => *n -= 1,
                _ => {
                    self.holders.remove(&b);
                }
            }
            self.last_removed.insert(b, at);
        }
    }

    fn held_by(&self, r: ReplicaId, b: BlockHash) -> bool {
        self.held.get(&r).is_some_and(|s| s.contains(&b))
    }

    /// Was `s` in a tool call when event `e` was applied? A call covers the
    /// events after its `ToolStart` and before its `ToolEnd` (or all later
    /// events if it hasn't ended). Positions, not timestamps, decide, so
    /// equal timestamps are ordered by the stream.
    fn paused_at(&self, s: SessionId, e: usize) -> Option<PauseKind> {
        let ps = self.pauses.get(&s)?;
        // Last pause starting before `e`. Pauses don't overlap, so it is
        // the only candidate.
        let i = ps.partition_point(|p| p.start < e);
        let p = ps.get(i.checked_sub(1)?)?;
        p.end.map_or(true, |end| e < end).then_some(p.kind)
    }

    /// Cause for one block that is not usable from `r`'s cache.
    fn miss_cause(&self, s: SessionId, r: ReplicaId, b: BlockHash) -> Cause {
        if !self.ever_stored.contains(&b) {
            Cause::Cold
        } else if self.holders.get(&b).is_some_and(|&n| n > 0) {
            debug_assert!(!self.held_by(r, b));
            Cause::WrongReplica
        } else {
            // Which kind of pause, if any, the eviction fell in decides
            // between tool_pause, user_wait and capacity.
            self.last_removed
                .get(&b)
                .and_then(|&e| self.paused_at(s, e))
                .map_or(Cause::Capacity, PauseKind::cause)
        }
    }

    /// The cause of each of a request's full blocks as things stand now:
    /// `None` for a block in the cached prefix, else why it must be
    /// computed. This is what [`Classifier::observe`] uses for a
    /// [`Event::Request`]; it is public so that tools such as a tier
    /// simulator can attribute individual blocks. A request doesn't change
    /// the cache state, so calling this just before or after observing the
    /// request gives the same answer.
    pub fn block_causes(
        &self,
        session: SessionId,
        replica: ReplicaId,
        blocks: &[BlockHash],
    ) -> Vec<Option<Cause>> {
        // Cached prefix length, then the first miss's cause carries over.
        let hits = blocks
            .iter()
            .take_while(|&&b| self.held_by(replica, b))
            .count();
        let mut out = vec![None; hits];
        let mut prefix_cause: Option<Cause> = None;
        for &b in &blocks[hits..] {
            let c = if self.held_by(replica, b) {
                // Cached, but after a miss: unusable. Inherit the first cause.
                prefix_cause.expect("a miss precedes any block after the hit prefix")
            } else {
                self.miss_cause(session, replica, b)
            };
            prefix_cause.get_or_insert(c);
            out.push(Some(c));
        }
        out
    }

    /// Whether `replica` holds `block` right now.
    pub fn holds(&self, replica: ReplicaId, block: BlockHash) -> bool {
        self.held_by(replica, block)
    }

    #[allow(clippy::too_many_arguments)]
    fn classify(
        &self,
        index: usize,
        t: u64,
        session: SessionId,
        replica: ReplicaId,
        blocks: &[BlockHash],
        block_size: u32,
        tail_tokens: u32,
    ) -> RequestReport {
        let bs = u64::from(block_size);
        let mut computed = [0u64; Cause::COUNT];
        let causes = self.block_causes(session, replica, blocks);
        let hits = causes.iter().take_while(|c| c.is_none()).count();
        for c in causes.into_iter().flatten() {
            computed[c.index()] += bs;
        }
        computed[Cause::Cold.index()] += u64::from(tail_tokens);
        RequestReport {
            index,
            t_us: t,
            session,
            replica,
            hit_tokens: hits as u64 * bs,
            computed,
            tail_tokens: u64::from(tail_tokens),
        }
    }
}
