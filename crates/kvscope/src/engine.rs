// SPDX-License-Identifier: MIT OR Apache-2.0
//! Turning one replica's vLLM event stream into engine-log records.
//!
//! An engine log is JSON Lines, one record per event, in kvscope's trace
//! format. `block_stored` records also carry the stored blocks' `parent`
//! and `token_ids`, which `kvscope merge` uses to map prompt tokens to
//! block ids. Trace readers ignore those extra fields, so an engine log is
//! itself a valid trace of engine events.
//!
//! What the model counts as "the replica's prefix cache" is GPU blocks of
//! KV-cache group 0. Events for other media (CPU or storage offload tiers)
//! and other groups (hybrid models) are skipped and counted in [`Stats`].

use crate::vllm::{Batch, VllmEvent};
use kvscope_core::ReplicaId;
use serde_json::{json, Value};

/// Counters reported when the listener stops.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Stats {
    pub batches: u64,
    pub records: u64,
    pub duplicates: u64,
    /// Sequence numbers that never arrived, live or by replay.
    pub missing: u64,
    pub skipped_medium: u64,
    pub skipped_group: u64,
    pub unknown_events: u64,
    /// Stored blocks whose hash also covers LoRA or extra keys; prompt
    /// lookup by tokens can't match these.
    pub extra_key_blocks: u64,
}

/// What a newly arrived sequence number means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arrival {
    /// The next one expected (or the first seen).
    InOrder,
    /// Already seen (a replay overlapping live messages).
    Duplicate,
    /// Messages `from..to` (exclusive) are missing before this one.
    Gap { from: u64, to: u64 },
}

/// One replica's stream state.
#[derive(Debug)]
pub struct EngineStream {
    replica: ReplicaId,
    last_seq: Option<u64>,
    pub stats: Stats,
}

impl EngineStream {
    pub fn new(replica: ReplicaId) -> Self {
        EngineStream {
            replica,
            last_seq: None,
            stats: Stats::default(),
        }
    }

    pub fn last_seq(&self) -> Option<u64> {
        self.last_seq
    }

    /// Classify `seq` against what has been seen. Doesn't record it.
    pub fn check(&self, seq: u64) -> Arrival {
        match self.last_seq {
            None => Arrival::InOrder,
            Some(last) if seq <= last => Arrival::Duplicate,
            Some(last) if seq == last + 1 => Arrival::InOrder,
            Some(last) => Arrival::Gap {
                from: last + 1,
                to: seq,
            },
        }
    }

    /// Record that `n` sequence numbers are lost for good.
    pub fn mark_missing(&mut self, n: u64) {
        self.stats.missing += n;
    }

    /// Apply batch `seq`, returning its records. A duplicate returns none.
    /// Call [`check`](Self::check) first to fill gaps by replay.
    pub fn apply(&mut self, seq: u64, batch: &Batch) -> Vec<Value> {
        if self.check(seq) == Arrival::Duplicate {
            self.stats.duplicates += 1;
            return Vec::new();
        }
        if let Arrival::Gap { from, to } = self.check(seq) {
            self.stats.missing += to - from;
        }
        self.last_seq = Some(seq);
        self.stats.batches += 1;
        let t_us = (batch.ts * 1e6).round().max(0.0) as u64;
        let r = self.replica;
        let mut out = Vec::new();
        for e in &batch.events {
            match e {
                VllmEvent::Stored {
                    hashes,
                    parent,
                    token_ids,
                    block_size,
                    medium,
                    group_idx,
                    has_extra_keys,
                } => {
                    if !self.in_model(medium.as_deref(), *group_idx) {
                        continue;
                    }
                    if *has_extra_keys {
                        self.stats.extra_key_blocks += hashes.len() as u64;
                    }
                    out.push(json!({
                        "kind": "block_stored", "t_us": t_us, "replica": r, "blocks": hashes,
                        "parent": parent, "token_ids": token_ids, "block_size": block_size,
                    }));
                }
                VllmEvent::Removed {
                    hashes,
                    medium,
                    group_idx,
                } => {
                    if self.in_model(medium.as_deref(), *group_idx) {
                        out.push(json!({"kind": "block_removed", "t_us": t_us, "replica": r, "blocks": hashes}));
                    }
                }
                VllmEvent::Cleared => {
                    out.push(json!({"kind": "all_blocks_cleared", "t_us": t_us, "replica": r}))
                }
                VllmEvent::Unknown(_) => self.stats.unknown_events += 1,
            }
        }
        self.stats.records += out.len() as u64;
        out
    }

    fn in_model(&mut self, medium: Option<&str>, group: Option<i64>) -> bool {
        if !matches!(medium, None | Some("GPU")) {
            self.stats.skipped_medium += 1;
            false
        } else if !matches!(group, None | Some(0)) {
            self.stats.skipped_group += 1;
            false
        } else {
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(ts: f64, events: Vec<VllmEvent>) -> Batch {
        Batch {
            ts,
            events,
            data_parallel_rank: None,
        }
    }

    fn stored(ids: &[u64], medium: &str, group: Option<i64>) -> VllmEvent {
        VllmEvent::Stored {
            hashes: ids.to_vec(),
            parent: None,
            token_ids: vec![1; ids.len() * 2],
            block_size: 2,
            medium: Some(medium.into()),
            group_idx: group,
            has_extra_keys: false,
        }
    }

    #[test]
    fn records_carry_replica_time_and_tokens() {
        let mut s = EngineStream::new(3);
        let recs = s.apply(
            10,
            &batch(1.25, vec![stored(&[5, 6], "GPU", None), VllmEvent::Cleared]),
        );
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0]["t_us"], 1_250_000);
        assert_eq!(recs[0]["replica"], 3);
        assert_eq!(recs[0]["blocks"], json!([5, 6]));
        assert_eq!(recs[0]["token_ids"], json!([1, 1, 1, 1]));
        assert_eq!(recs[1]["kind"], "all_blocks_cleared");
        // An engine record is a valid trace event.
        let e: kvscope_core::Event = serde_json::from_value(recs[0].clone()).unwrap();
        assert!(matches!(
            e,
            kvscope_core::Event::BlockStored { replica: 3, .. }
        ));
    }

    #[test]
    fn gaps_and_duplicates() {
        let mut s = EngineStream::new(0);
        assert_eq!(s.check(4), Arrival::InOrder);
        s.apply(4, &batch(0.0, vec![]));
        assert_eq!(s.check(5), Arrival::InOrder);
        assert_eq!(s.check(4), Arrival::Duplicate);
        assert_eq!(s.check(8), Arrival::Gap { from: 5, to: 8 });
        assert!(s.apply(3, &batch(0.0, vec![VllmEvent::Cleared])).is_empty());
        s.apply(8, &batch(0.0, vec![]));
        assert_eq!(s.stats.duplicates, 1);
        assert_eq!(s.stats.missing, 3);
        assert_eq!(s.last_seq(), Some(8));
    }

    #[test]
    fn only_gpu_group_zero_is_modelled() {
        let mut s = EngineStream::new(0);
        let recs = s.apply(
            0,
            &batch(
                0.0,
                vec![
                    stored(&[1], "CPU", None),
                    stored(&[2], "GPU", Some(1)),
                    stored(&[3], "GPU", Some(0)),
                    VllmEvent::Removed {
                        hashes: vec![1],
                        medium: Some("STORAGE".into()),
                        group_idx: None,
                    },
                    VllmEvent::Unknown("X".into()),
                ],
            ),
        );
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0]["blocks"], json!([3]));
        assert_eq!(
            (
                s.stats.skipped_medium,
                s.stats.skipped_group,
                s.stats.unknown_events
            ),
            (2, 1, 1)
        );
    }
}
