// SPDX-License-Identifier: MIT OR Apache-2.0
//! Turning one replica's vLLM event stream into engine-log records.
//!
//! An engine log is JSON Lines, one record per event, in kvscope's trace
//! format. `block_stored` records also carry the stored blocks' `parent`
//! and `token_ids`, which `kvscope merge` uses to map prompt tokens to
//! block ids. Trace readers ignore those extra fields, so an engine log is
//! itself a valid trace of engine events.
//!
//! What the model counts as "the replica's prefix cache" is the GPU blocks
//! of one KV-cache group:
//!
//! - Events with no group (single-group models on older vLLM) are modelled.
//! - When vLLM names each group's kind, the modelled group is the first one
//!   seen whose kind is `full_attention` or `mla_attention`. Hybrid models
//!   also have Mamba or sliding-window groups, whose blocks follow different
//!   rules and whose hashes repeat those of the attention group, so only one
//!   group is modelled. Removals don't name a kind, so a group's kind is
//!   learned from its stores.
//! - Older vLLM that numbers groups but doesn't name kinds: group 0.
//!
//! Skipped events (other media such as CPU or storage offload tiers, other
//! groups, stores with no block hashes, events that couldn't be decoded) are
//! counted in [`Stats`], never fatal.

use crate::vllm::{Batch, VllmEvent};
use kvscope_core::ReplicaId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Group kinds that behave as a plain prefix cache.
const PREFIX_KINDS: [&str; 2] = ["full_attention", "mla_attention"];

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
    /// Store events with no block hashes (Mamba groups send these).
    pub skipped_no_hashes: u64,
    pub unknown_events: u64,
    /// Events that couldn't be decoded, and the last reason.
    pub malformed_events: u64,
    pub last_malformed: Option<String>,
    /// Each KV-cache group's kind, as vLLM named it.
    pub group_kinds: BTreeMap<i64, String>,
    /// The group being modelled, once known.
    pub modelled_group: Option<i64>,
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
                    kind,
                    has_extra_keys,
                } => {
                    if !self.in_model(medium.as_deref(), *group_idx, kind.as_deref()) {
                        continue;
                    }
                    if hashes.is_empty() {
                        self.stats.skipped_no_hashes += 1;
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
                    if self.in_model(medium.as_deref(), *group_idx, None) && !hashes.is_empty() {
                        out.push(json!({"kind": "block_removed", "t_us": t_us, "replica": r, "blocks": hashes}));
                    }
                }
                VllmEvent::Cleared => {
                    out.push(json!({"kind": "all_blocks_cleared", "t_us": t_us, "replica": r}))
                }
                VllmEvent::Unknown(_) => self.stats.unknown_events += 1,
                VllmEvent::Malformed(why) => self.note_malformed(why.clone()),
            }
        }
        self.stats.records += out.len() as u64;
        out
    }

    /// Count an event or batch that couldn't be decoded.
    pub fn note_malformed(&mut self, why: String) {
        self.stats.malformed_events += 1;
        self.stats.last_malformed = Some(why);
    }

    fn in_model(&mut self, medium: Option<&str>, group: Option<i64>, kind: Option<&str>) -> bool {
        if !matches!(medium, None | Some("GPU")) {
            self.stats.skipped_medium += 1;
            return false;
        }
        let modelled = match group {
            None => true,
            Some(g) => {
                if let Some(k) = kind {
                    self.stats
                        .group_kinds
                        .entry(g)
                        .or_insert_with(|| k.to_owned());
                }
                let st = &mut self.stats;
                match st.modelled_group {
                    Some(m) => g == m,
                    None => match st.group_kinds.get(&g) {
                        Some(k) if PREFIX_KINDS.contains(&k.as_str()) => {
                            st.modelled_group = Some(g);
                            true
                        }
                        Some(_) => false,
                        // vLLM that doesn't name kinds at all: group 0.
                        None => st.group_kinds.is_empty() && g == 0,
                    },
                }
            }
        };
        if !modelled {
            self.stats.skipped_group += 1;
        }
        modelled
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
            kind: None,
            has_extra_keys: false,
        }
    }

    fn stored_kind(ids: &[u64], group: i64, kind: &str) -> VllmEvent {
        let VllmEvent::Stored {
            hashes,
            parent,
            token_ids,
            block_size,
            medium,
            has_extra_keys,
            ..
        } = stored(ids, "GPU", None)
        else {
            unreachable!()
        };
        VllmEvent::Stored {
            hashes,
            parent,
            token_ids,
            block_size,
            medium,
            group_idx: Some(group),
            kind: Some(kind.into()),
            has_extra_keys,
        }
    }

    fn removed(ids: &[u64], group: Option<i64>) -> VllmEvent {
        VllmEvent::Removed {
            hashes: ids.to_vec(),
            medium: Some("GPU".into()),
            group_idx: group,
        }
    }

    #[test]
    fn hybrid_model_uses_the_attention_group_only() {
        // Kevin's Qwen3.5 run: three Mamba groups and one full-attention
        // group, with the same hashes appearing in several groups, and
        // Mamba stores that carry no hashes.
        let mut s = EngineStream::new(0);
        let no_hashes = VllmEvent::Stored {
            hashes: vec![],
            parent: None,
            token_ids: vec![],
            block_size: 0,
            medium: Some("GPU".into()),
            group_idx: Some(1),
            kind: Some("mamba".into()),
            has_extra_keys: false,
        };
        let recs = s.apply(
            0,
            &batch(
                0.0,
                vec![
                    stored_kind(&[7], 0, "mamba"),
                    no_hashes,
                    stored_kind(&[7, 8], 3, "full_attention"),
                    removed(&[7], Some(0)), // Mamba group's copy: not the prefix cache
                    removed(&[8], Some(3)),
                    stored_kind(&[9], 2, "mamba"),
                ],
            ),
        );
        let kinds: Vec<_> = recs
            .iter()
            .map(|r| (r["kind"].as_str().unwrap(), r["blocks"].clone()))
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("block_stored", json!([7, 8])),
                ("block_removed", json!([8]))
            ]
        );
        assert_eq!(s.stats.modelled_group, Some(3));
        assert_eq!(
            s.stats.skipped_no_hashes, 0,
            "the hashless store is in group 1, skipped as a group first"
        );
        assert_eq!(s.stats.skipped_group, 4);
        assert_eq!(
            s.stats.group_kinds.get(&3).map(String::as_str),
            Some("full_attention")
        );
    }

    #[test]
    fn hashless_and_malformed_events_are_counted_not_fatal() {
        let mut s = EngineStream::new(0);
        let recs = s.apply(
            0,
            &batch(
                0.0,
                vec![
                    stored(&[], "GPU", None),
                    VllmEvent::Malformed("event 1: bad".into()),
                    stored(&[4], "GPU", None),
                ],
            ),
        );
        assert_eq!(recs.len(), 1);
        assert_eq!(
            (s.stats.skipped_no_hashes, s.stats.malformed_events),
            (1, 1)
        );
        assert_eq!(s.stats.last_malformed.as_deref(), Some("event 1: bad"));
    }

    #[test]
    fn older_vllm_without_kinds_models_group_zero() {
        let mut s = EngineStream::new(0);
        let recs = s.apply(
            0,
            &batch(
                0.0,
                vec![stored(&[1], "GPU", Some(0)), stored(&[2], "GPU", Some(1))],
            ),
        );
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0]["blocks"], json!([1]));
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
