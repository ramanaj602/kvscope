// SPDX-License-Identifier: MIT OR Apache-2.0
//! `kvscope listen-vllm`: subscribe to one vLLM replica's KV-cache events
//! and write them to an engine log.
//!
//! vLLM publishes on a ZMQ PUB socket (`--kv-events-config` `endpoint`). A
//! subscriber that falls behind, or connects late, loses messages. vLLM
//! keeps recent batches for a ROUTER `replay_endpoint`: a client sends the
//! first sequence number it wants and gets every buffered batch from there,
//! then an end marker (sequence number -1). With `--replay`, the listener
//! uses it twice: on the first live message, to fetch everything vLLM still
//! has from sequence 0, and whenever a live sequence number skips ahead.

use crate::engine::{Arrival, EngineStream, Stats};
use crate::vllm::{decode_message, decode_seq, Batch, END_SEQ};
use anyhow::{bail, Context, Result};
use bytes::Bytes;
use kvscope_core::ReplicaId;
use std::io::Write;
use std::time::Duration;
use zeromq::{DealerSocket, Socket, SocketRecv, SocketSend, SubSocket, ZmqMessage};

pub struct ListenConfig {
    pub replica: ReplicaId,
    pub endpoint: String,
    pub replay: Option<String>,
    pub topic: String,
    /// Stop after this many live messages (for tests and short captures).
    pub max_messages: Option<u64>,
    /// Stop after this long with no live message.
    pub idle_timeout: Option<Duration>,
}

fn frames(m: &ZmqMessage) -> Vec<&[u8]> {
    m.iter().map(|b| b.as_ref()).collect()
}

/// Fetch batches `from..` (up to `to`, exclusive) from the replay endpoint.
async fn replay(endpoint: &str, from: u64, to: Option<u64>) -> Result<Vec<(u64, ZmqMessage)>> {
    let mut s = DealerSocket::new();
    s.connect(endpoint)
        .await
        .with_context(|| format!("connecting to replay endpoint {endpoint}"))?;
    let mut req = ZmqMessage::from(Bytes::new());
    req.push_back(Bytes::copy_from_slice(&from.to_be_bytes()));
    s.send(req).await?;
    let mut out = Vec::new();
    loop {
        let m = tokio::time::timeout(Duration::from_secs(5), s.recv())
            .await
            .context("replay endpoint did not answer")??;
        // [empty delimiter, topic, seq, payload]
        let f = frames(&m);
        if f.len() != 4 {
            bail!("replay message has {} frames, expected 4", f.len());
        }
        let seq = decode_seq(f[2])?;
        if seq == END_SEQ {
            break;
        }
        if to.is_none_or(|t| seq < t) {
            out.push((seq, m));
        }
    }
    Ok(out)
}

/// Decode and apply one message (live: frames 0..3; replayed: 1..4).
/// A batch that can't be decoded is counted and skipped; only a failure to
/// write the engine log stops the listener.
fn handle(stream: &mut EngineStream, f: &[&[u8]], out: &mut impl Write) -> Result<()> {
    match decode_message(f) {
        Ok((seq, batch)) => {
            for rec in stream.apply(seq, &batch) {
                serde_json::to_writer(&mut *out, &rec)?;
                out.write_all(b"\n")?;
            }
        }
        Err(e) => {
            // Still count the sequence number, so it isn't reported as a gap.
            if let Some(seq) = f.get(1).and_then(|b| decode_seq(b).ok()) {
                stream.apply(
                    seq,
                    &Batch {
                        ts: 0.0,
                        events: Vec::new(),
                        data_parallel_rank: None,
                    },
                );
            }
            eprintln!("kvscope: skipping a batch that could not be decoded: {e:#}");
            stream.note_malformed(format!("{e:#}"));
        }
    }
    Ok(())
}

/// Run until stopped by `max_messages`, `idle_timeout` or Ctrl-C.
pub async fn listen(cfg: &ListenConfig, out: &mut impl Write) -> Result<Stats> {
    let mut sub = SubSocket::new();
    sub.connect(&cfg.endpoint)
        .await
        .with_context(|| format!("connecting to {}", cfg.endpoint))?;
    sub.subscribe(&cfg.topic).await?;
    let mut stream = EngineStream::new(cfg.replica);
    let mut live = 0u64;
    let mut first = true;
    loop {
        let next = async {
            match cfg.idle_timeout {
                Some(d) => tokio::time::timeout(d, sub.recv()).await.ok(),
                None => Some(sub.recv().await),
            }
        };
        let m = tokio::select! {
            m = next => match m {
                Some(m) => m?,
                None => break, // idle
            },
            _ = tokio::signal::ctrl_c() => break,
        };
        let f = frames(&m);
        if f.len() != 3 {
            eprintln!("kvscope: skipping a message with {} frames", f.len());
            continue;
        }
        let Ok(seq) = decode_seq(f[1]) else {
            eprintln!("kvscope: skipping a message with a bad sequence number");
            stream.note_malformed("bad sequence number".into());
            continue;
        };
        // Fill what's missing before this message, if we can.
        let gap = match stream.check(seq) {
            Arrival::Gap { from, to } => Some((from, to)),
            Arrival::InOrder if first && seq > 0 => Some((0, seq)),
            _ => None,
        };
        first = false;
        if let (Some((from, to)), Some(ep)) = (gap, &cfg.replay) {
            match replay(ep, from, Some(to)).await {
                Ok(msgs) => {
                    if let Some((s0, _)) = msgs.first() {
                        if *s0 > from {
                            eprintln!("kvscope: replica {}: batches {from}..{s0} are no longer in vLLM's replay buffer", cfg.replica);
                            stream.mark_missing(s0 - from);
                        }
                    }
                    for (_, m) in &msgs {
                        handle(&mut stream, &frames(m)[1..], out)?;
                    }
                }
                Err(e) => eprintln!("kvscope: replica {}: replay failed: {e:#}", cfg.replica),
            }
        } else if let Some((from, to)) = gap {
            if from > 0 {
                eprintln!(
                    "kvscope: replica {}: missed batches {from}..{to} (no --replay endpoint)",
                    cfg.replica
                );
            }
        }
        handle(&mut stream, &f, out)?;
        out.flush()?;
        live += 1;
        if cfg.max_messages.is_some_and(|n| live >= n) {
            break;
        }
    }
    out.flush()?;
    Ok(stream.stats)
}
