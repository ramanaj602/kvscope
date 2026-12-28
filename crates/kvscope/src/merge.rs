// SPDX-License-Identifier: MIT OR Apache-2.0
//! `kvscope merge`: engine logs + harness logs → one trace.
//!
//! Inputs are JSON Lines. Engine logs come from `kvscope listen-vllm`, one
//! per replica. Harness logs come from the agent harness and hold
//! `tool_start`, `tool_end` and `prompt` records:
//!
//! ```json
//! {"kind":"prompt","t_us":2100,"session":7,"replica":0,"token_ids":[101,2023,...]}
//! ```
//!
//! A prompt carries token ids, not block hashes. Merge turns it into a
//! `request` by walking the blocks stored so far: block `i` of the prompt is
//! the stored block whose parent is block `i - 1` and whose tokens are the
//! prompt's `i`-th chunk. This mirrors how vLLM chains block hashes, without
//! recomputing them. A chunk never stored gets a fresh id, which the
//! classifier reports as `cold`; every block after it does too, since its
//! parent is new. Tokens past the last full block are the request's tail.
//!
//! Records are ordered by `t_us`; records with equal times keep the order
//! of the files on the command line and of lines within each file.

use crate::synth::Recipe;
use anyhow::{bail, Context, Result};
use kvscope_core::{BlockHash, Event, ReplicaId, SessionId};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::BufRead;

/// Counters for the merge summary.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MergeStats {
    pub records: u64,
    pub prompts: u64,
    /// Prompt blocks matched to a stored block.
    pub matched_blocks: u64,
    /// Prompt blocks never stored before (fresh ids, reported as cold).
    pub new_blocks: u64,
    /// `block_stored` records whose tokens didn't divide into its blocks.
    pub unchained_stores: u64,
    /// Harness records that aren't trace events (`response`,
    /// `replay_meta`), read and left out of the trace.
    pub skipped: u64,
    /// Replayed requests that failed (a `response` with `ok: false`). Their
    /// prompts are in the trace, but vLLM may not have computed all of them.
    pub failed_requests: u64,
}

fn yes() -> bool {
    true
}

/// The input records merge understands. Trace events pass through.
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Input {
    BlockStored {
        t_us: u64,
        replica: ReplicaId,
        blocks: Vec<BlockHash>,
        #[serde(default)]
        parent: Option<BlockHash>,
        #[serde(default)]
        token_ids: Vec<u32>,
        #[serde(default)]
        block_size: Option<u32>,
    },
    Prompt {
        t_us: u64,
        session: SessionId,
        replica: ReplicaId,
        #[serde(default)]
        token_ids: Vec<u32>,
        /// In place of `token_ids`: how to rebuild them (from `kvscope replay`).
        #[serde(default)]
        synth: Option<Recipe>,
        #[serde(default)]
        block_size: Option<u32>,
    },
    ToolStart {
        t_us: u64,
        session: SessionId,
        #[serde(flatten)]
        gap: MainGap,
    },
    UserWaitStart {
        t_us: u64,
        session: SessionId,
        #[serde(flatten)]
        gap: MainGap,
    },
    ToolEnd {
        t_us: u64,
        session: SessionId,
    },
    UserWaitEnd {
        t_us: u64,
        session: SessionId,
    },
    /// Timing of a replayed request; for latency reports, not the trace.
    Response {
        t_us: u64,
        #[serde(default = "yes")]
        ok: bool,
        /// The request's session and send time, which match its prompt.
        #[serde(default)]
        session: Option<SessionId>,
        #[serde(default)]
        sent_us: Option<u64>,
        /// Time to first token: the request was admitted before then.
        #[serde(default)]
        ttft_us: Option<u64>,
    },
    /// The settings a replay ran with.
    ReplayMeta {
        t_us: u64,
    },
    #[serde(untagged)]
    Other(Event),
}

/// Marks a pause the harness labelled from a main-agent gap alone, so
/// `--user-wait-after` may label it again.
#[derive(Debug, Default, Deserialize)]
struct MainGap {
    #[serde(default)]
    main: bool,
    /// The recorded gap the pause replays.
    #[serde(default)]
    gap_us: Option<u64>,
}

impl Input {
    fn t_us(&self) -> u64 {
        match self {
            Input::BlockStored { t_us, .. }
            | Input::Prompt { t_us, .. }
            | Input::ToolStart { t_us, .. }
            | Input::UserWaitStart { t_us, .. }
            | Input::ToolEnd { t_us, .. }
            | Input::UserWaitEnd { t_us, .. }
            | Input::Response { t_us, .. }
            | Input::ReplayMeta { t_us } => *t_us,
            Input::Other(e) => e.t_us(),
        }
    }
}

/// Read one JSON Lines input.
fn read_inputs(r: impl BufRead, name: &str) -> Result<Vec<Input>> {
    let mut out = Vec::new();
    for (i, line) in r.lines().enumerate() {
        let line = line.with_context(|| format!("reading {name}"))?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(
            serde_json::from_str(&line)
                .with_context(|| format!("{name}:{}: not a kvscope record", i + 1))?,
        );
    }
    Ok(out)
}

/// Prompt-token → block-id lookup, built from stored blocks.
#[derive(Debug, Default)]
pub struct BlockChain {
    children: HashMap<(Option<BlockHash>, Vec<u32>), BlockHash>,
    /// Block size seen in each replica's stores.
    block_size: HashMap<ReplicaId, u32>,
}

impl BlockChain {
    /// Learn the chain of blocks in one store. Returns false if the tokens
    /// don't divide evenly into the blocks.
    pub fn learn(
        &mut self,
        replica: ReplicaId,
        blocks: &[BlockHash],
        parent: Option<BlockHash>,
        tokens: &[u32],
        bs: u32,
    ) -> bool {
        let n = bs as usize;
        if n == 0 || tokens.len() != blocks.len() * n {
            return false;
        }
        self.block_size.insert(replica, bs);
        let mut p = parent;
        for (b, chunk) in blocks.iter().zip(tokens.chunks(n)) {
            self.children.insert((p, chunk.to_vec()), *b);
            p = Some(*b);
        }
        true
    }

    /// Block ids for a prompt, the tail length, and how many blocks matched.
    pub fn resolve(&self, tokens: &[u32], bs: u32) -> (Vec<BlockHash>, u32, usize) {
        let n = bs as usize;
        let full = tokens.len() / n;
        let mut out = Vec::with_capacity(full);
        let mut parent = None;
        let mut matched = 0;
        let mut known = true;
        for chunk in tokens.chunks_exact(n) {
            let id = match known
                .then(|| self.children.get(&(parent, chunk.to_vec())))
                .flatten()
            {
                Some(&id) => {
                    matched += 1;
                    id
                }
                None => {
                    known = false;
                    fresh_id(parent, chunk)
                }
            };
            out.push(id);
            parent = Some(id);
        }
        (out, (tokens.len() % n) as u32, matched)
    }
}

/// A deterministic id for a block nobody stored (FNV-1a over parent and
/// tokens). Deterministic so repeated merges give identical traces.
fn fresh_id(parent: Option<BlockHash>, tokens: &[u32]) -> BlockHash {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |b: u8| {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for b in parent.unwrap_or(u64::MAX).to_le_bytes() {
        eat(b);
    }
    for t in tokens {
        for b in t.to_le_bytes() {
            eat(b);
        }
    }
    h
}

/// When a request is placed in the trace, which decides what counts as
/// cached for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum At {
    /// When vLLM admitted it: just before vLLM first stored one of its
    /// blocks after it was sent, and no later than its first token. This is
    /// when vLLM looks up the cache, so blocks evicted while the request
    /// waited in vLLM's queue count as computed (as `capacity`, since the
    /// session wasn't paused).
    #[default]
    Admission,
    /// When the harness sent it. Blocks evicted while it then waited in
    /// vLLM's queue count as hits, which overstates hits when requests
    /// queue. Kept to measure that difference.
    Send,
}

/// Merge named inputs into one time-ordered trace, with requests placed at
/// admission.
pub fn merge(
    inputs: Vec<(String, Box<dyn BufRead>)>,
    default_block_size: u32,
) -> Result<(Vec<Event>, MergeStats)> {
    merge_with(inputs, default_block_size, None)
}

/// When vLLM admitted each prompt, by its index in `all`: just before vLLM
/// first stored one of the prompt's blocks after the prompt was sent (that
/// store is its prefill), and no later than its first token. Also returns
/// the block size each replica's stores use.
fn admission_times(
    all: &[(u64, usize, usize, Input)],
    default_block_size: u32,
) -> (HashMap<usize, u64>, HashMap<ReplicaId, u32>) {
    let mut full = BlockChain::default();
    let mut stores: HashMap<(ReplicaId, BlockHash), Vec<u64>> = HashMap::new();
    let mut ttft: HashMap<(SessionId, u64), u64> = HashMap::new();
    for (t, _, _, rec) in all {
        match rec {
            Input::BlockStored {
                replica,
                blocks,
                parent,
                token_ids,
                block_size,
                ..
            } => {
                if let Some(bs) = block_size {
                    full.learn(*replica, blocks, *parent, token_ids, *bs);
                }
                for &b in blocks {
                    stores.entry((*replica, b)).or_default().push(*t);
                }
            }
            Input::Response {
                session: Some(s),
                sent_us: Some(sent),
                ttft_us: Some(d),
                ..
            } => {
                ttft.insert((*s, *sent), *d);
            }
            _ => {}
        }
    }
    // `all` is sorted by time, so each store list is too.
    let mut admit = HashMap::new();
    for (i, (t, _, _, rec)) in all.iter().enumerate() {
        let Input::Prompt {
            session,
            replica,
            token_ids,
            synth,
            block_size,
            ..
        } = rec
        else {
            continue;
        };
        let tokens = match synth {
            Some(r) => r.tokens(),
            None => token_ids.clone(),
        };
        let bs = block_size
            .or_else(|| full.block_size.get(replica).copied())
            .unwrap_or(default_block_size);
        if bs == 0 {
            continue;
        }
        let (blocks, _, _) = full.resolve(&tokens, bs);
        let first_store = blocks
            .iter()
            .filter_map(|b| {
                let v = stores.get(&(*replica, *b))?;
                v.get(v.partition_point(|&x| x <= *t)).copied()
            })
            .min();
        let first_token = ttft.get(&(*session, *t)).map(|d| t + d);
        let at = match (first_store, first_token) {
            (Some(f), Some(ft)) => (f - 1).min(ft),
            (Some(f), None) => f - 1,
            (None, Some(ft)) => ft,
            (None, None) => *t,
        };
        admit.insert(i, at.max(*t));
    }
    (admit, full.block_size)
}

/// [`merge`], and if `user_wait_after_us` is set, label every main-agent
/// pause the harness marked (`"main":true` with `gap_us`) again: a user
/// wait if its recorded gap is at least the cutoff, a tool call otherwise.
/// One GPU run can then be reported at several cutoffs.
pub fn merge_with(
    inputs: Vec<(String, Box<dyn BufRead>)>,
    default_block_size: u32,
    user_wait_after_us: Option<u64>,
) -> Result<(Vec<Event>, MergeStats)> {
    merge_at(
        inputs,
        default_block_size,
        user_wait_after_us,
        At::Admission,
    )
}

/// [`merge_with`], placing requests as `at` says.
pub fn merge_at(
    inputs: Vec<(String, Box<dyn BufRead>)>,
    default_block_size: u32,
    user_wait_after_us: Option<u64>,
    at: At,
) -> Result<(Vec<Event>, MergeStats)> {
    let mut all: Vec<(u64, usize, usize, Input)> = Vec::new();
    for (f, (name, r)) in inputs.into_iter().enumerate() {
        for (l, rec) in read_inputs(r, &name)?.into_iter().enumerate() {
            all.push((rec.t_us(), f, l, rec));
        }
    }
    all.sort_by_key(|&(t, f, l, _)| (t, f, l));

    // Each replica's block size from all its stores, so that a prompt sent
    // before its replica's first store still splits into the right blocks;
    // and with `At::Admission`, each prompt's admission time.
    let (admit, block_sizes) = admission_times(&all, default_block_size);
    if at == At::Admission {
        for (i, entry) in all.iter_mut().enumerate() {
            if let Some(&a) = admit.get(&i) {
                entry.0 = a;
            }
        }
        all.sort_by_key(|&(t, f, l, _)| (t, f, l));
    }

    let mut chain = BlockChain {
        block_size: block_sizes,
        ..BlockChain::default()
    };
    let mut stats = MergeStats::default();
    // Sessions whose open pause was labelled again, and its new kind.
    let mut relabelled: HashMap<SessionId, bool> = HashMap::new();
    let relabel = |gap: &MainGap, was_user: bool| -> bool {
        match (user_wait_after_us, gap.main, gap.gap_us) {
            (Some(cut), true, Some(g)) => g >= cut,
            _ => was_user,
        }
    };
    let mut out = Vec::with_capacity(all.len());
    for (sort_t, _, _, rec) in all {
        stats.records += 1;
        out.push(match rec {
            Input::Response { ok, .. } => {
                stats.skipped += 1;
                if !ok {
                    stats.failed_requests += 1;
                }
                continue;
            }
            Input::ReplayMeta { .. } => {
                stats.skipped += 1;
                continue;
            }
            Input::BlockStored {
                t_us,
                replica,
                blocks,
                parent,
                token_ids,
                block_size,
            } => {
                if let Some(bs) = block_size {
                    if !chain.learn(replica, &blocks, parent, &token_ids, bs) {
                        stats.unchained_stores += 1;
                    }
                }
                Event::BlockStored {
                    t_us,
                    replica,
                    blocks,
                }
            }
            Input::ToolStart { t_us, session, gap } => {
                let user = relabel(&gap, false);
                relabelled.insert(session, user);
                pause_start(t_us, session, user)
            }
            Input::UserWaitStart { t_us, session, gap } => {
                let user = relabel(&gap, true);
                relabelled.insert(session, user);
                pause_start(t_us, session, user)
            }
            Input::ToolEnd { t_us, session } => {
                let user = relabelled.remove(&session).unwrap_or(false);
                pause_end(t_us, session, user)
            }
            Input::UserWaitEnd { t_us, session } => {
                let user = relabelled.remove(&session).unwrap_or(true);
                pause_end(t_us, session, user)
            }
            Input::Prompt {
                t_us: _,
                session,
                replica,
                token_ids,
                synth,
                block_size,
            } => {
                let token_ids = match synth {
                    Some(r) => r.tokens(),
                    None => token_ids,
                };
                let bs = block_size
                    .or_else(|| chain.block_size.get(&replica).copied())
                    .unwrap_or(default_block_size);
                if bs == 0 {
                    bail!("prompt at t_us={sort_t}: block size is 0");
                }
                let (blocks, tail_tokens, matched) = chain.resolve(&token_ids, bs);
                let t_us = sort_t;
                stats.prompts += 1;
                stats.matched_blocks += matched as u64;
                stats.new_blocks += (blocks.len() - matched) as u64;
                Event::Request {
                    t_us,
                    session,
                    replica,
                    blocks,
                    block_size: bs,
                    tail_tokens,
                }
            }
            Input::Other(e) => e,
        });
    }
    Ok((out, stats))
}

fn pause_start(t_us: u64, session: SessionId, user: bool) -> Event {
    if user {
        Event::UserWaitStart { t_us, session }
    } else {
        Event::ToolStart { t_us, session }
    }
}

fn pause_end(t_us: u64, session: SessionId, user: bool) -> Event {
    if user {
        Event::UserWaitEnd { t_us, session }
    } else {
        Event::ToolEnd { t_us, session }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(name: &str, text: &str) -> (String, Box<dyn BufRead>) {
        (
            name.to_owned(),
            Box::new(std::io::Cursor::new(text.to_owned().into_bytes())),
        )
    }

    #[test]
    fn prompts_map_to_stored_blocks() {
        let engine = r#"
{"kind":"block_stored","t_us":10,"replica":0,"blocks":[100,101],"parent":null,"token_ids":[1,2,3,4],"block_size":2}
{"kind":"block_removed","t_us":30,"replica":0,"blocks":[101]}
"#;
        let harness = r#"
{"kind":"tool_start","t_us":20,"session":7}
{"kind":"tool_end","t_us":40,"session":7}
{"kind":"prompt","t_us":50,"session":7,"replica":0,"token_ids":[1,2,3,4,5,6,9]}
"#;
        let (events, stats) = merge(vec![input("e", engine), input("h", harness)], 16).unwrap();
        assert_eq!(events.len(), 5);
        let Event::Request {
            blocks,
            block_size,
            tail_tokens,
            ..
        } = &events[4]
        else {
            panic!()
        };
        assert_eq!(*block_size, 2, "taken from the replica's stores");
        assert_eq!(&blocks[..2], &[100, 101]);
        assert_eq!(*tail_tokens, 1);
        assert_eq!((stats.matched_blocks, stats.new_blocks), (2, 1));

        // End to end with the classifier: block 100 is a hit, 101 was
        // evicted during session 7's tool call, the third block is new.
        let mut c = kvscope_core::Classifier::new();
        let r = events
            .iter()
            .filter_map(|e| c.observe(e).unwrap())
            .next()
            .unwrap();
        assert_eq!(r.hit_tokens, 2);
        assert_eq!(r.computed_for(kvscope_core::Cause::ToolPause), 2);
        assert_eq!(r.computed_for(kvscope_core::Cause::Cold), 3);
    }

    #[test]
    fn synthetic_prompts_match_what_vllm_stored() {
        // The harness logs a recipe; vLLM stored the tokens it was sent, in
        // 16-token blocks.
        let recipe = Recipe {
            seed: 3,
            blocks: vec![0, 1],
            block_tokens: 64,
            token_lo: 1000,
            token_hi: 30000,
            tail: 0,
            tail_key: 0,
        };
        let toks = recipe.tokens();
        let ids: Vec<u64> = (0..8).collect();
        let store = serde_json::json!({"kind":"block_stored","t_us":10,"replica":0,
            "blocks": ids, "parent": null, "token_ids": toks, "block_size": 16});
        let prompt = serde_json::json!({"kind":"prompt","t_us":20,"session":1,"replica":0,
            "synth": recipe});
        let (events, stats) = merge(
            vec![
                input("e", &store.to_string()),
                input("h", &prompt.to_string()),
            ],
            16,
        )
        .unwrap();
        assert_eq!((stats.matched_blocks, stats.new_blocks), (8, 0));
        let Event::Request { blocks, .. } = &events[1] else {
            panic!()
        };
        assert_eq!(blocks, &ids);
    }

    #[test]
    fn a_new_block_breaks_the_chain() {
        let mut c = BlockChain::default();
        assert!(c.learn(0, &[1, 2], None, &[5, 5, 6, 6], 2));
        // Second chunk differs, so the third can't be block 2's child even
        // though block 2's tokens follow.
        let (b, tail, matched) = c.resolve(&[5, 5, 9, 9, 6, 6], 2);
        assert_eq!(b[0], 1);
        assert_ne!(b[2], 2);
        assert_eq!((tail, matched), (0, 1));
        // Same parent and tokens always give the same fresh id.
        assert_eq!(c.resolve(&[5, 5, 9, 9], 2).0, b[..2]);
        assert!(
            !c.learn(0, &[1], None, &[1, 2, 3], 2),
            "tokens must divide into blocks"
        );
    }

    #[test]
    fn equal_times_keep_input_order_and_bad_lines_are_named() {
        let a = r#"{"kind":"tool_start","t_us":5,"session":1}"#;
        let b = r#"{"kind":"block_removed","t_us":5,"replica":0,"blocks":[1]}"#;
        let (e, _) = merge(vec![input("a", a), input("b", b)], 16).unwrap();
        assert!(matches!(e[0], Event::ToolStart { .. }));
        let err = merge(vec![input("bad.jsonl", "{\"kind\":\"nope\"}")], 16).unwrap_err();
        assert!(format!("{err:#}").contains("bad.jsonl:1"));
    }

    /// Session 7 sends a prompt for blocks 100-101 plus a new block. Block
    /// 101 is evicted while the prompt waits in vLLM's queue; vLLM then
    /// admits it and stores the new block 102.
    fn queued_inputs() -> Vec<(String, Box<dyn BufRead>)> {
        let engine = r#"
{"kind":"block_stored","t_us":10,"replica":0,"blocks":[100,101],"parent":null,"token_ids":[1,2,3,4],"block_size":2}
{"kind":"block_removed","t_us":60,"replica":0,"blocks":[101]}
{"kind":"block_stored","t_us":80,"replica":0,"blocks":[101,102],"parent":100,"token_ids":[3,4,5,6],"block_size":2}
"#;
        let harness = r#"
{"kind":"prompt","t_us":50,"session":7,"replica":0,"token_ids":[1,2,3,4,5,6]}
{"kind":"response","t_us":95,"session":7,"sent_us":50,"ttft_us":40,"ok":true}
"#;
        vec![input("e", engine), input("h", harness)]
    }

    fn classify(events: &[Event]) -> kvscope_core::RequestReport {
        let mut c = kvscope_core::Classifier::new();
        events
            .iter()
            .filter_map(|e| c.observe(e).unwrap())
            .next()
            .unwrap()
    }

    #[test]
    fn requests_are_placed_at_admission() {
        let (events, _) = merge_at(queued_inputs(), 16, None, At::Admission).unwrap();
        let t = events
            .iter()
            .find_map(|e| match e {
                Event::Request { t_us, .. } => Some(*t_us),
                _ => None,
            })
            .unwrap();
        // Just before vLLM stored its blocks at 80, after the eviction at 60.
        assert_eq!(t, 79);
        let r = classify(&events);
        assert_eq!(r.hit_tokens, 2);
        assert_eq!(r.computed_for(kvscope_core::Cause::Capacity), 2);
        assert_eq!(r.computed_for(kvscope_core::Cause::Cold), 2);
    }

    #[test]
    fn placed_at_send_the_queued_eviction_looks_like_a_hit() {
        let (events, _) = merge_at(queued_inputs(), 16, None, At::Send).unwrap();
        let r = classify(&events);
        assert_eq!(r.hit_tokens, 4);
        assert_eq!(r.computed_for(kvscope_core::Cause::Capacity), 0);
    }

    #[test]
    fn admission_is_no_later_than_the_first_token() {
        // First token at 50 + 20 = 70, before the store at 80.
        let mut inputs = queued_inputs();
        let harness = r#"
{"kind":"prompt","t_us":50,"session":7,"replica":0,"token_ids":[1,2,3,4,5,6]}
{"kind":"response","t_us":95,"session":7,"sent_us":50,"ttft_us":20,"ok":true}
"#;
        inputs[1] = input("h", harness);
        let (events, _) = merge_at(inputs, 16, None, At::Admission).unwrap();
        let t = events
            .iter()
            .find_map(|e| match e {
                Event::Request { t_us, .. } => Some(*t_us),
                _ => None,
            })
            .unwrap();
        assert_eq!(t, 70);
    }

    #[test]
    fn a_prompt_before_any_store_takes_the_replicas_block_size() {
        let engine = r#"
{"kind":"block_stored","t_us":80,"replica":0,"blocks":[100,101],"parent":null,"token_ids":[1,2,3,4],"block_size":2}
"#;
        let harness = r#"
{"kind":"prompt","t_us":50,"session":7,"replica":0,"token_ids":[1,2,3,4]}
"#;
        let (events, _) = merge_at(
            vec![input("e", engine), input("h", harness)],
            16,
            None,
            At::Send,
        )
        .unwrap();
        let bs = events
            .iter()
            .find_map(|e| match e {
                Event::Request { block_size, .. } => Some(*block_size),
                _ => None,
            })
            .unwrap();
        assert_eq!(bs, 2, "not the default of 16");
    }
}
