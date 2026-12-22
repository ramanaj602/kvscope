// SPDX-License-Identifier: MIT OR Apache-2.0
//! Decoding vLLM's KV-cache event stream.
//!
//! vLLM's `ZmqEventPublisher` sends each batch as three ZMQ frames:
//! `[topic, seq, payload]`, where `seq` is a big-endian `u64` and `payload`
//! is MessagePack written by `msgspec`. The payload is an `EventBatch`,
//! encoded as an array: `[ts, events]` or `[ts, events, data_parallel_rank]`,
//! with `ts` in wall-clock seconds.
//!
//! Events are tagged structs. Current vLLM encodes each as a map whose
//! `type` key names the event (`BlockStored`, `BlockRemoved`,
//! `AllBlocksCleared`). Older releases encoded them as arrays whose first
//! element is that name, followed by the fields in declaration order. Both
//! are accepted here.
//!
//! Hybrid models (attention plus Mamba layers, or sliding-window layers)
//! have several KV-cache groups. Each event names its group (`group_idx`),
//! and store events also name the group's kind (`kv_cache_spec_kind`, such
//! as `full_attention` or `mamba`). Some events carry no block hashes at
//! all. A single event that can't be decoded becomes
//! [`VllmEvent::Malformed`] rather than failing its whole batch.
//!
//! Block hashes are either 32-byte SHA-256 values (the default) or, with
//! `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES`, the low 64 bits of that value as
//! an integer. [`block_id`] maps both to the same `u64`, so one block has
//! one id on every replica and in either mode.

use anyhow::{anyhow, bail, Context, Result};
use rmpv::Value;

/// One decoded `EventBatch`.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    /// Wall-clock seconds when vLLM built the batch.
    pub ts: f64,
    pub events: Vec<VllmEvent>,
    pub data_parallel_rank: Option<i64>,
}

/// One vLLM KV-cache event, reduced to what kvscope uses.
#[derive(Debug, Clone, PartialEq)]
pub enum VllmEvent {
    Stored {
        hashes: Vec<u64>,
        parent: Option<u64>,
        /// Token ids of all the stored blocks, concatenated.
        token_ids: Vec<u32>,
        block_size: u32,
        medium: Option<String>,
        group_idx: Option<i64>,
        /// The group's kind (`full_attention`, `mamba`, ...), when vLLM sends it.
        kind: Option<String>,
        /// LoRA or extra hash keys (multimodal, cache salt) are set, so the
        /// tokens alone don't identify these blocks.
        has_extra_keys: bool,
    },
    Removed {
        hashes: Vec<u64>,
        medium: Option<String>,
        group_idx: Option<i64>,
    },
    Cleared,
    /// An event type this version of kvscope doesn't know.
    Unknown(String),
    /// An event that couldn't be decoded, with the reason.
    Malformed(String),
}

/// Map a vLLM block hash (bytes or int) to kvscope's `u64` block id: the
/// low 64 bits, read big-endian, which is exactly what vLLM's int mode
/// publishes.
pub fn block_id(v: &Value) -> Result<u64> {
    match v {
        Value::Integer(i) => i
            .as_u64()
            .or_else(|| i.as_i64().map(|x| x as u64))
            .ok_or_else(|| anyhow!("block hash integer out of range")),
        Value::Binary(b) => {
            let mut buf = [0u8; 8];
            let tail = &b[b.len().saturating_sub(8)..];
            buf[8 - tail.len()..].copy_from_slice(tail);
            Ok(u64::from_be_bytes(buf))
        }
        other => bail!("block hash must be bytes or an integer, got {other}"),
    }
}

/// Split a published message into its sequence number and batch.
pub fn decode_message(frames: &[&[u8]]) -> Result<(u64, Batch)> {
    let [_topic, seq, payload] = frames else {
        bail!(
            "expected 3 frames (topic, seq, payload), got {}",
            frames.len()
        );
    };
    Ok((decode_seq(seq)?, decode_batch(payload)?))
}

/// vLLM's sequence numbers: 8 bytes, big-endian.
pub fn decode_seq(b: &[u8]) -> Result<u64> {
    let arr: [u8; 8] = b
        .try_into()
        .map_err(|_| anyhow!("sequence number must be 8 bytes, got {}", b.len()))?;
    Ok(u64::from_be_bytes(arr))
}

/// The replay endpoint ends its answer with sequence number -1.
pub const END_SEQ: u64 = u64::MAX;

pub fn decode_batch(payload: &[u8]) -> Result<Batch> {
    let v = rmpv::decode::read_value(&mut &payload[..]).context("payload is not MessagePack")?;
    let Value::Array(parts) = v else {
        bail!("EventBatch must be an array")
    };
    let ts = match parts.first() {
        Some(Value::F64(x)) => *x,
        Some(Value::F32(x)) => f64::from(*x),
        Some(Value::Integer(i)) => i.as_f64().unwrap_or(0.0),
        _ => bail!("EventBatch.ts missing or not a number"),
    };
    let Some(Value::Array(raw)) = parts.get(1) else {
        bail!("EventBatch.events missing")
    };
    let data_parallel_rank = parts.get(2).and_then(Value::as_i64);
    let events = raw
        .iter()
        .enumerate()
        .map(|(i, e)| {
            decode_event(e)
                .unwrap_or_else(|err| VllmEvent::Malformed(format!("event {i}: {err:#}")))
        })
        .collect();
    Ok(Batch {
        ts,
        events,
        data_parallel_rank,
    })
}

/// Field access for an event in either encoding.
enum Fields<'a> {
    Map(&'a [(Value, Value)]),
    Array(&'a [Value]),
}

impl<'a> Fields<'a> {
    /// `pos` counts from the first field after the tag.
    fn get(&self, name: &str, pos: usize) -> Option<&'a Value> {
        let v = match self {
            Fields::Map(m) => m
                .iter()
                .find(|(k, _)| k.as_str() == Some(name))
                .map(|(_, v)| v),
            Fields::Array(a) => a.get(pos),
        };
        v.filter(|v| !v.is_nil())
    }
}

fn decode_event(v: &Value) -> Result<VllmEvent> {
    let (tag, f) = match v {
        Value::Map(m) => {
            let tag = m
                .iter()
                .find(|(k, _)| k.as_str() == Some("type"))
                .and_then(|(_, v)| v.as_str())
                .ok_or_else(|| anyhow!("event map has no \"type\""))?;
            (tag, Fields::Map(m))
        }
        Value::Array(a) => {
            let tag = a
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("event array has no tag"))?;
            (tag, Fields::Array(&a[1..]))
        }
        other => bail!("event must be a map or array, got {other}"),
    };
    // Some events (Mamba groups of hybrid models) come with no hashes.
    let hashes = |pos| -> Result<Vec<u64>> {
        match f.get("block_hashes", pos) {
            Some(Value::Array(a)) => a.iter().map(block_id).collect(),
            None => Ok(Vec::new()),
            Some(other) => bail!("block_hashes must be an array, got {other}"),
        }
    };
    let medium = |pos| {
        f.get("medium", pos)
            .and_then(Value::as_str)
            .map(str::to_owned)
    };
    match tag {
        // Field order (array form): block_hashes, parent_block_hash,
        // token_ids, block_size, lora_id, medium, lora_name, extra_keys,
        // group_idx, kv_cache_spec_kind, ...
        "BlockStored" => {
            let hashes = hashes(0)?;
            let token_ids = match f.get("token_ids", 2) {
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|t| {
                        t.as_u64()
                            .and_then(|x| u32::try_from(x).ok())
                            .ok_or_else(|| anyhow!("bad token id"))
                    })
                    .collect::<Result<_>>()?,
                None => Vec::new(),
                Some(other) => bail!("token_ids must be an array, got {other}"),
            };
            let block_size = match f
                .get("block_size", 3)
                .and_then(Value::as_u64)
                .and_then(|x| u32::try_from(x).ok())
            {
                Some(b) => b,
                None if hashes.is_empty() => 0,
                None => bail!("block_size missing"),
            };
            let extra = match f.get("extra_keys", 7) {
                Some(Value::Array(a)) => a.iter().any(|x| !x.is_nil()),
                _ => false,
            };
            Ok(VllmEvent::Stored {
                hashes,
                parent: f.get("parent_block_hash", 1).map(block_id).transpose()?,
                token_ids,
                block_size,
                medium: medium(5),
                group_idx: f.get("group_idx", 8).and_then(Value::as_i64),
                kind: f
                    .get("kv_cache_spec_kind", 9)
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                has_extra_keys: extra
                    || f.get("lora_name", 6).is_some()
                    || f.get("lora_id", 4).is_some(),
            })
        }
        // Field order: block_hashes, medium, group_idx, ...
        "BlockRemoved" => Ok(VllmEvent::Removed {
            hashes: hashes(0)?,
            medium: medium(1),
            group_idx: f.get("group_idx", 2).and_then(Value::as_i64),
        }),
        "AllBlocksCleared" => Ok(VllmEvent::Cleared),
        other => Ok(VllmEvent::Unknown(other.to_owned())),
    }
}

/// Encoding helpers, used by tests and the fake publisher.
pub mod encode {
    use rmpv::Value;

    pub fn batch(ts: f64, events: Vec<Value>) -> Vec<u8> {
        let mut out = Vec::new();
        rmpv::encode::write_value(
            &mut out,
            &Value::Array(vec![Value::F64(ts), Value::Array(events)]),
        )
        .expect("writing to a Vec cannot fail");
        out
    }

    fn map(fields: Vec<(&str, Value)>) -> Value {
        Value::Map(
            fields
                .into_iter()
                .map(|(k, v)| (Value::from(k), v))
                .collect(),
        )
    }

    /// A 32-byte hash whose low 8 bytes are `id`, as vLLM's SHA-256 mode sends.
    pub fn hash32(id: u64) -> Value {
        let mut b = vec![0xAB; 24];
        b.extend_from_slice(&id.to_be_bytes());
        Value::Binary(b)
    }

    /// `BlockStored` in current vLLM's map form.
    pub fn stored(ids: &[u64], parent: Option<u64>, tokens: &[u32], block_size: u32) -> Value {
        map(vec![
            ("type", Value::from("BlockStored")),
            (
                "block_hashes",
                Value::Array(ids.iter().map(|&i| hash32(i)).collect()),
            ),
            ("parent_block_hash", parent.map_or(Value::Nil, hash32)),
            (
                "token_ids",
                Value::Array(tokens.iter().map(|&t| Value::from(t)).collect()),
            ),
            ("block_size", Value::from(block_size)),
            ("lora_id", Value::Nil),
            ("medium", Value::from("GPU")),
            ("lora_name", Value::Nil),
        ])
    }

    pub fn removed(ids: &[u64]) -> Value {
        map(vec![
            ("type", Value::from("BlockRemoved")),
            (
                "block_hashes",
                Value::Array(ids.iter().map(|&i| hash32(i)).collect()),
            ),
            ("medium", Value::from("GPU")),
        ])
    }

    /// `BlockStored` for one KV-cache group of a hybrid model.
    pub fn stored_in_group(
        ids: &[u64],
        parent: Option<u64>,
        tokens: &[u32],
        block_size: u32,
        group: i64,
        kind: &str,
    ) -> Value {
        let Value::Map(mut m) = stored(ids, parent, tokens, block_size) else {
            unreachable!()
        };
        m.push((Value::from("group_idx"), Value::from(group)));
        m.push((Value::from("kv_cache_spec_kind"), Value::from(kind)));
        Value::Map(m)
    }

    /// `BlockRemoved` for one group. Removals don't carry the group's kind.
    pub fn removed_in_group(ids: &[u64], group: i64) -> Value {
        let Value::Map(mut m) = removed(ids) else {
            unreachable!()
        };
        m.push((Value::from("group_idx"), Value::from(group)));
        Value::Map(m)
    }

    /// A Mamba-group store with no block hashes, as hybrid models send.
    pub fn stored_without_hashes(group: i64) -> Value {
        map(vec![
            ("type", Value::from("BlockStored")),
            ("block_hashes", Value::Nil),
            ("parent_block_hash", Value::Nil),
            ("medium", Value::from("GPU")),
            ("group_idx", Value::from(group)),
            ("kv_cache_spec_kind", Value::from("mamba")),
        ])
    }

    pub fn cleared() -> Value {
        map(vec![("type", Value::from("AllBlocksCleared"))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_and_int_hashes_give_the_same_id() {
        let bytes = encode::hash32(0x0102_0304_0506_0708);
        let int = Value::from(0x0102_0304_0506_0708u64);
        assert_eq!(block_id(&bytes).unwrap(), block_id(&int).unwrap());
    }

    #[test]
    fn map_form_round_trips() {
        let p = encode::batch(
            1.5,
            vec![
                encode::stored(&[1, 2], None, &[10, 11, 12, 13], 2),
                encode::removed(&[1]),
                encode::cleared(),
            ],
        );
        let b = decode_batch(&p).unwrap();
        assert_eq!(b.ts, 1.5);
        assert_eq!(b.data_parallel_rank, None);
        assert_eq!(
            b.events,
            vec![
                VllmEvent::Stored {
                    hashes: vec![1, 2],
                    parent: None,
                    token_ids: vec![10, 11, 12, 13],
                    block_size: 2,
                    medium: Some("GPU".into()),
                    group_idx: None,
                    kind: None,
                    has_extra_keys: false,
                },
                VllmEvent::Removed {
                    hashes: vec![1],
                    medium: Some("GPU".into()),
                    group_idx: None
                },
                VllmEvent::Cleared,
            ]
        );
    }

    #[test]
    fn older_array_form_and_int_hashes_decode() {
        // vLLM <= 0.9: ["BlockStored", hashes, parent, tokens, block_size, lora_id]
        let ev = Value::Array(vec![
            Value::from("BlockStored"),
            Value::Array(vec![Value::from(7u64)]),
            Value::from(6u64),
            Value::Array(vec![Value::from(1u32), Value::from(2u32)]),
            Value::from(2u32),
            Value::Nil,
        ]);
        let rm = Value::Array(vec![
            Value::from("BlockRemoved"),
            Value::Array(vec![Value::from(7u64)]),
        ]);
        let mut p = Vec::new();
        rmpv::encode::write_value(
            &mut p,
            &Value::Array(vec![
                Value::F64(2.0),
                Value::Array(vec![ev, rm]),
                Value::from(3),
            ]),
        )
        .unwrap();
        let b = decode_batch(&p).unwrap();
        assert_eq!(b.data_parallel_rank, Some(3));
        assert!(
            matches!(&b.events[0], VllmEvent::Stored { hashes, parent: Some(6), medium: None, .. } if hashes == &[7])
        );
        assert!(
            matches!(&b.events[1], VllmEvent::Removed { hashes, medium: None, .. } if hashes == &[7])
        );
    }

    #[test]
    fn hybrid_model_events_decode() {
        let p = encode::batch(
            0.0,
            vec![
                encode::stored_without_hashes(0),
                encode::stored_in_group(&[9], None, &[1, 2], 2, 3, "full_attention"),
                encode::removed_in_group(&[9], 3),
            ],
        );
        let b = decode_batch(&p).unwrap();
        assert!(
            matches!(&b.events[0], VllmEvent::Stored { hashes, kind: Some(k), group_idx: Some(0), .. } if hashes.is_empty() && k == "mamba")
        );
        assert!(
            matches!(&b.events[1], VllmEvent::Stored { kind: Some(k), group_idx: Some(3), .. } if k == "full_attention")
        );
        assert!(matches!(
            &b.events[2],
            VllmEvent::Removed {
                group_idx: Some(3),
                ..
            }
        ));
        // One bad event is reported, not fatal to the batch.
        let bad = encode::batch(0.0, vec![Value::from(7), encode::cleared()]);
        let b = decode_batch(&bad).unwrap();
        assert!(matches!(&b.events[0], VllmEvent::Malformed(m) if m.starts_with("event 0")));
        assert_eq!(b.events[1], VllmEvent::Cleared);
    }

    #[test]
    fn messages_and_bad_input() {
        let p = encode::batch(0.0, vec![]);
        let (seq, b) = decode_message(&[b"", &5u64.to_be_bytes(), &p]).unwrap();
        assert_eq!((seq, b.events.len()), (5, 0));
        assert!(decode_message(&[b"", &p]).is_err());
        assert!(decode_seq(&[1, 2]).is_err());
        assert!(decode_batch(b"\xc1").is_err());
        assert_eq!(decode_seq(&(-1i64).to_be_bytes()).unwrap(), END_SEQ);
        let unknown = encode::batch(
            0.0,
            vec![Value::Map(vec![(
                Value::from("type"),
                Value::from("Future"),
            )])],
        );
        assert_eq!(
            decode_batch(&unknown).unwrap().events,
            vec![VllmEvent::Unknown("Future".into())]
        );
    }
}
