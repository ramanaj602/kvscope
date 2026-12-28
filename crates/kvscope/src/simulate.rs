// SPDX-License-Identifier: MIT OR Apache-2.0
//! `kvscope simulate`: what a CPU-memory or SSD tier under the GPU cache
//! would have saved on a recorded run.
//!
//! The run's own engine events stay as they happened. A block the engine
//! evicts is written to the tier; a later request that would have
//! recomputed it reads it back instead, as far as the request's prefix
//! stays unbroken. A block read back lands on the GPU just as a recomputed
//! one does (the engine stores it either way), so the GPU's history is the
//! same with and without the tier, and with an empty tier the result equals
//! `kvscope analyze`. What this leaves out is the feedback: a GPU that
//! recomputes less serves other requests sooner, which this replay of fixed
//! timestamps can't show. A real run with an offload tier checks that.
//!
//! By default a block is written to the tier when the GPU evicts it. With
//! `write_through`, it is written when the GPU stores it, as vLLM's own
//! CPU offload does; the tier then also holds blocks still on the GPU, and
//! writes more.
//!
//! The tier is per replica (each machine's own memory or disk), holds whole
//! blocks, and evicts by one of two policies:
//!
//! - `lru`: the least recently used block goes first.
//! - `pause-aware`: blocks last used by a session that is paused right now
//!   (in a tool call or waiting on its user) go last; among the rest, and
//!   among those, least recently used first.

use anyhow::{bail, Context, Result};
use kvscope_core::{read_trace, BlockHash, Cause, Classifier, Event, ReplicaId, SessionId};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::BufRead;

/// KV bytes per token for Qwen3-8B: 36 layers × 8 KV heads × 128 dims ×
/// 2 (K and V) × 2 bytes.
pub const QWEN3_8B_KV_BYTES_PER_TOKEN: u64 = 36 * 8 * 128 * 2 * 2;

/// How the tier chooses what to drop when it is full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Policy {
    Lru,
    PauseAware,
}

/// One tier to simulate.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TierSpec {
    pub name: String,
    /// Capacity per replica, in bytes.
    pub capacity_bytes: u64,
    /// Read bandwidth, bytes per second.
    pub read_bps: f64,
    /// Write bandwidth, bytes per second.
    pub write_bps: f64,
}

impl std::fmt::Display for TierSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}:{}:{}",
            self.name,
            self.capacity_bytes as f64 / 1e9,
            self.read_bps / 1e9,
            self.write_bps / 1e9
        )
    }
}

impl std::str::FromStr for TierSpec {
    type Err = anyhow::Error;

    /// `NAME:CAPACITY_GB:READ_GBPS:WRITE_GBPS`, e.g. `cpu:256:25:25` or
    /// `ssd:2000:5:3`. GB here are 10^9 bytes.
    fn from_str(s: &str) -> Result<Self> {
        let parts: Vec<&str> = s.split(':').collect();
        let [name, cap, read, write] = parts[..] else {
            bail!("a tier is NAME:CAPACITY_GB:READ_GBPS:WRITE_GBPS, got {s:?}");
        };
        let num = |v: &str, what: &str| -> Result<f64> {
            let x: f64 = v.parse().with_context(|| format!("{what} in {s:?}"))?;
            if !x.is_finite() || x < 0.0 {
                bail!("{what} in {s:?} must be a non-negative number");
            }
            Ok(x)
        };
        let (cap, read, write) = (
            num(cap, "capacity")?,
            num(read, "read speed")?,
            num(write, "write speed")?,
        );
        if read == 0.0 && cap > 0.0 {
            bail!("read speed in {s:?} must be above 0");
        }
        if name.is_empty() {
            bail!("a tier needs a name, got {s:?}");
        }
        Ok(TierSpec {
            name: name.to_string(),
            capacity_bytes: (cap * 1e9) as u64,
            read_bps: read * 1e9,
            write_bps: write * 1e9,
        })
    }
}

/// Prefill speed by prompt length, from `kvscope calibrate`'s CSV.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PrefillCurve {
    /// (prompt tokens, tokens per second), sorted by prompt tokens.
    points: Vec<(f64, f64)>,
}

impl PrefillCurve {
    /// Read a `prefill.csv`. Each prompt length's median speed is used.
    pub fn from_csv(input: impl BufRead) -> Result<Self> {
        let mut by_len: HashMap<u64, Vec<f64>> = HashMap::new();
        for (i, line) in input.lines().enumerate() {
            let line = line?;
            if i == 0 || line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < 5 {
                bail!("prefill CSV line {}: expected 5 fields", i + 1);
            }
            let len: u64 = f[0].trim().parse().context("prompt_tokens")?;
            let tps: f64 = f[4].trim().parse().context("prefill_tokens_per_s")?;
            if tps > 0.0 {
                by_len.entry(len).or_default().push(tps);
            }
        }
        let mut points: Vec<(f64, f64)> = by_len
            .into_iter()
            .map(|(len, mut v)| {
                v.sort_by(f64::total_cmp);
                (len as f64, v[v.len() / 2])
            })
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if points.is_empty() {
            bail!("the prefill CSV has no measurements");
        }
        Ok(Self { points })
    }

    /// A flat speed, for tests and when no calibration exists.
    pub fn flat(tokens_per_s: f64) -> Self {
        Self {
            points: vec![(1.0, tokens_per_s)],
        }
    }

    /// Tokens per second for a prompt of `len` tokens: linear between the
    /// measured lengths, flat beyond them.
    pub fn speed(&self, len: u64) -> f64 {
        let x = len as f64;
        let p = &self.points;
        if x <= p[0].0 {
            return p[0].1;
        }
        for w in p.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            if x <= x1 {
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
            }
        }
        p[p.len() - 1].1
    }

    /// Seconds to compute `tokens` of a prompt of `len` tokens.
    pub fn seconds(&self, tokens: u64, len: u64) -> f64 {
        if tokens == 0 {
            0.0
        } else {
            tokens as f64 / self.speed(len)
        }
    }
}

/// One replica's tier: whole blocks, evicted by policy.
#[derive(Debug)]
struct Tier {
    capacity: usize,
    policy: Policy,
    clock: u64,
    /// Block → (last use, owner session).
    entries: HashMap<BlockHash, (u64, SessionId)>,
    /// Per owner, its blocks by last use.
    by_owner: HashMap<SessionId, BTreeSet<(u64, BlockHash)>>,
    /// Owners whose sessions are not paused, by their oldest block.
    active: BTreeSet<(u64, SessionId)>,
    /// Owners whose sessions are paused, by their oldest block.
    paused: BTreeSet<(u64, SessionId)>,
}

impl Tier {
    fn new(capacity: usize, policy: Policy) -> Self {
        Self {
            capacity,
            policy,
            clock: 0,
            entries: HashMap::new(),
            by_owner: HashMap::new(),
            active: BTreeSet::new(),
            paused: BTreeSet::new(),
        }
    }

    fn contains(&self, b: BlockHash) -> bool {
        self.entries.contains_key(&b)
    }

    fn oldest(&self, s: SessionId) -> Option<u64> {
        self.by_owner
            .get(&s)
            .and_then(|set| set.first())
            .map(|&(t, _)| t)
    }

    /// Take `s` out of the owner index before its blocks change.
    fn unindex(&mut self, s: SessionId) {
        if let Some(t) = self.oldest(s) {
            self.active.remove(&(t, s));
            self.paused.remove(&(t, s));
        }
    }

    /// Put `s` back in the owner index, in the set its pause state picks.
    fn reindex(&mut self, s: SessionId, is_paused: bool) {
        if let Some(t) = self.oldest(s) {
            let protect = self.policy == Policy::PauseAware && is_paused;
            if protect {
                self.paused.insert((t, s));
            } else {
                self.active.insert((t, s));
            }
        }
    }

    /// Insert or refresh `b`, owned by `s`. Returns whether it was new (a
    /// write), and evicts as needed.
    fn put(&mut self, b: BlockHash, s: SessionId, paused: &HashSet<SessionId>) -> bool {
        if self.capacity == 0 {
            return false;
        }
        self.clock += 1;
        let now = self.clock;
        let is_new = match self.entries.get(&b).copied() {
            Some((t, old)) => {
                self.unindex(old);
                if let Some(set) = self.by_owner.get_mut(&old) {
                    set.remove(&(t, b));
                }
                self.reindex(old, paused.contains(&old));
                false
            }
            None => true,
        };
        self.unindex(s);
        self.entries.insert(b, (now, s));
        self.by_owner.entry(s).or_default().insert((now, b));
        self.reindex(s, paused.contains(&s));
        while self.entries.len() > self.capacity {
            self.evict_one(paused);
        }
        is_new
    }

    fn evict_one(&mut self, paused: &HashSet<SessionId>) {
        let Some(&(_, owner)) = self.active.first().or_else(|| self.paused.first()) else {
            return;
        };
        self.unindex(owner);
        let set = self.by_owner.get_mut(&owner).expect("indexed owner");
        let (_, b) = set.pop_first().expect("indexed owner has a block");
        if set.is_empty() {
            self.by_owner.remove(&owner);
        }
        self.entries.remove(&b);
        self.reindex(owner, paused.contains(&owner));
    }

    /// `s` started or ended a pause.
    fn set_paused(&mut self, s: SessionId, is_paused: bool) {
        self.unindex(s);
        self.reindex(s, is_paused);
    }
}

/// Totals for one tier and policy.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Outcome {
    pub tier: String,
    pub policy: Option<Policy>,
    pub requests: u64,
    pub prompt_tokens: u64,
    /// Computed tokens per cause, indexed by [`Cause::index`].
    pub computed: [u64; Cause::COUNT],
    /// Tokens read from the tier instead of computed, per original cause.
    pub loaded: [u64; Cause::COUNT],
    /// GPU prefill seconds, without and with the tier.
    pub prefill_s_without: f64,
    pub prefill_s_with: f64,
    /// Seconds spent reading from the tier.
    pub read_s: f64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    /// For requests that read from the tier: change in time to first token,
    /// in seconds (negative is faster), without and with prefetch.
    pub ttft_change_s: Vec<f64>,
    pub ttft_change_prefetch_s: Vec<f64>,
}

impl Outcome {
    pub fn computed_tokens(&self) -> u64 {
        self.computed.iter().sum()
    }

    pub fn loaded_tokens(&self) -> u64 {
        self.loaded.iter().sum()
    }
}

/// Settings shared by all simulated tiers.
#[derive(Debug, Clone)]
pub struct SimConfig {
    pub tiers: Vec<TierSpec>,
    pub policies: Vec<Policy>,
    pub kv_bytes_per_token: u64,
    pub prefill: PrefillCurve,
    /// Write each block to the tier when the GPU stores it, not when the
    /// GPU evicts it.
    pub write_through: bool,
}

/// The result of one simulation pass.
#[derive(Debug, Serialize)]
pub struct Simulation {
    pub duration_s: f64,
    pub block_tokens: u32,
    pub write_through: bool,
    pub baseline: Outcome,
    pub outcomes: Vec<Outcome>,
}

struct Run {
    spec: TierSpec,
    out: Outcome,
    tiers: HashMap<ReplicaId, Tier>,
    policy: Policy,
}

impl Run {
    /// Write `blocks` to `replica`'s tier, counting the bytes of new ones.
    fn write(
        &mut self,
        replica: ReplicaId,
        blocks: &[BlockHash],
        block_bytes: u64,
        owner: &HashMap<BlockHash, SessionId>,
        paused: &HashSet<SessionId>,
    ) {
        let cap =
            usize::try_from(self.spec.capacity_bytes / block_bytes.max(1)).unwrap_or(usize::MAX);
        let policy = self.policy;
        let tier = self
            .tiers
            .entry(replica)
            .or_insert_with(|| Tier::new(cap, policy));
        for &b in blocks {
            let s = owner.get(&b).copied().unwrap_or(SessionId::MAX);
            if tier.put(b, s, paused) {
                self.out.bytes_written += block_bytes;
            }
        }
    }
}

/// Replay `input` once, against every tier and policy at the same time.
pub fn simulate(input: impl BufRead, cfg: &SimConfig) -> Result<Simulation> {
    let mut classifier = Classifier::new();
    let mut baseline = Outcome {
        tier: "none".into(),
        ..Outcome::default()
    };
    let mut runs: Vec<Run> = Vec::new();
    for spec in &cfg.tiers {
        for &policy in &cfg.policies {
            runs.push(Run {
                spec: spec.clone(),
                out: Outcome {
                    tier: spec.name.clone(),
                    policy: Some(policy),
                    ..Outcome::default()
                },
                tiers: HashMap::new(),
                policy,
            });
        }
    }
    // Who last asked for each block: the owner a tier records for it.
    let mut owner: HashMap<BlockHash, SessionId> = HashMap::new();
    let mut paused: HashSet<SessionId> = HashSet::new();
    let mut block_tokens: Option<u32> = None;
    let (mut first_t, mut last_t) = (None::<u64>, 0u64);

    for (i, e) in read_trace(input).enumerate() {
        let e = e?;
        first_t.get_or_insert(e.t_us());
        last_t = e.t_us();
        match &e {
            Event::BlockRemoved {
                replica, blocks, ..
            } => {
                if !cfg.write_through {
                    // Only blocks the replica really held are evictions.
                    let evicted: Vec<BlockHash> = blocks
                        .iter()
                        .copied()
                        .filter(|&b| classifier.holds(*replica, b))
                        .collect();
                    let block_bytes =
                        cfg.kv_bytes_per_token * u64::from(block_tokens.unwrap_or(16));
                    for run in &mut runs {
                        run.write(*replica, &evicted, block_bytes, &owner, &paused);
                    }
                }
            }
            Event::BlockStored {
                replica, blocks, ..
            } => {
                if cfg.write_through {
                    let block_bytes =
                        cfg.kv_bytes_per_token * u64::from(block_tokens.unwrap_or(16));
                    for run in &mut runs {
                        run.write(*replica, blocks, block_bytes, &owner, &paused);
                    }
                }
            }
            Event::AllBlocksCleared { .. } => {
                bail!("trace event {i}: a cleared cache isn't simulated (vLLM was reset mid-run)")
            }
            Event::ToolStart { session, .. } | Event::UserWaitStart { session, .. } => {
                paused.insert(*session);
                for run in &mut runs {
                    for tier in run.tiers.values_mut() {
                        tier.set_paused(*session, true);
                    }
                }
            }
            Event::ToolEnd { session, .. } | Event::UserWaitEnd { session, .. } => {
                paused.remove(session);
                for run in &mut runs {
                    for tier in run.tiers.values_mut() {
                        tier.set_paused(*session, false);
                    }
                }
            }
            Event::Request {
                session,
                replica,
                blocks,
                block_size,
                tail_tokens,
                ..
            } => {
                block_tokens.get_or_insert(*block_size);
                let bs = u64::from(*block_size);
                let causes = classifier.block_causes(*session, *replica, blocks);
                let len = blocks.len() as u64 * bs + u64::from(*tail_tokens);
                let tail = u64::from(*tail_tokens);
                let mut base_computed = [0u64; Cause::COUNT];
                for c in causes.iter().flatten() {
                    base_computed[c.index()] += bs;
                }
                base_computed[Cause::Cold.index()] += tail;
                let base_tokens: u64 = base_computed.iter().sum();
                let base_s = cfg.prefill.seconds(base_tokens, len);
                add(&mut baseline, len, &base_computed, base_s);

                let block_bytes = cfg.kv_bytes_per_token * bs;
                for run in &mut runs {
                    let tier = run.tiers.get_mut(replica);
                    let mut loaded = [0u64; Cause::COUNT];
                    let mut computed = base_computed;
                    let mut read_blocks = 0u64;
                    if let Some(tier) = tier {
                        // Extend the prefix: GPU-held blocks are free, tier
                        // blocks are read, the first block in neither ends it.
                        for (&b, c) in blocks.iter().zip(&causes) {
                            let Some(c) = c else { continue };
                            let on_gpu = classifier.holds(*replica, b);
                            if !on_gpu && !tier.contains(b) {
                                break;
                            }
                            if !on_gpu {
                                read_blocks += 1;
                            }
                            computed[c.index()] -= bs;
                            loaded[c.index()] += bs;
                        }
                        for &b in blocks {
                            if tier.contains(b) {
                                tier.put(b, *session, &paused);
                            }
                        }
                    }
                    let with_tokens: u64 = computed.iter().sum();
                    let with_s = cfg.prefill.seconds(with_tokens, len);
                    add(&mut run.out, len, &computed, with_s);
                    run.out.prefill_s_without += base_s;
                    for (a, l) in run.out.loaded.iter_mut().zip(loaded) {
                        *a += l;
                    }
                    if read_blocks > 0 {
                        let bytes = read_blocks * block_bytes;
                        let read_s = bytes as f64 / run.spec.read_bps;
                        run.out.bytes_read += bytes;
                        run.out.read_s += read_s;
                        run.out.ttft_change_s.push(read_s + with_s - base_s);
                        run.out.ttft_change_prefetch_s.push(with_s - base_s);
                    }
                }
                for &b in blocks {
                    owner.insert(b, *session);
                }
            }
        }
        classifier
            .observe(&e)
            .with_context(|| format!("trace event {i}"))?;
    }
    baseline.prefill_s_without = baseline.prefill_s_with;
    Ok(Simulation {
        duration_s: last_t.saturating_sub(first_t.unwrap_or(0)) as f64 / 1e6,
        block_tokens: block_tokens.unwrap_or(0),
        write_through: cfg.write_through,
        baseline,
        outcomes: runs.into_iter().map(|r| r.out).collect(),
    })
}

fn add(o: &mut Outcome, len: u64, computed: &[u64; Cause::COUNT], s: f64) {
    o.requests += 1;
    o.prompt_tokens += len;
    for (a, c) in o.computed.iter_mut().zip(computed) {
        *a += c;
    }
    o.prefill_s_with += s;
}

fn pct(n: f64, d: f64) -> String {
    if d == 0.0 {
        "-".into()
    } else {
        format!("{:.1}%", 100.0 * n / d)
    }
}

fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let i = ((q * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1;
    s[i]
}

/// A plain-text report.
pub fn render(sim: &Simulation) -> String {
    let mut s = String::new();
    let b = &sim.baseline;
    let prompt = b.prompt_tokens as f64;
    let _ = writeln!(
        s,
        "run: {:.0} s, {} requests, {} prompt tokens, {}-token blocks; tier written on {}",
        sim.duration_s,
        b.requests,
        b.prompt_tokens,
        sim.block_tokens,
        if sim.write_through {
            "store (write-through)"
        } else {
            "eviction"
        }
    );
    let _ = writeln!(
        s,
        "no tier: {} computed ({} of prompt), {:.0} s of GPU prefill",
        b.computed_tokens(),
        pct(b.computed_tokens() as f64, prompt),
        b.prefill_s_with
    );
    let _ = writeln!(
        s,
        "  of which tool_pause {}, user_wait {}, capacity {} of prompt",
        pct(b.computed[Cause::ToolPause.index()] as f64, prompt),
        pct(b.computed[Cause::UserWait.index()] as f64, prompt),
        pct(b.computed[Cause::Capacity.index()] as f64, prompt),
    );
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "{:<10} {:<12} {:>9} {:>16} {:>11} {:>11} {:>14} {:>8}",
        "tier",
        "policy",
        "computed",
        "prefill saved",
        "TTFT p50",
        "TTFT p95",
        "p50 prefetch",
        "TB/day"
    );
    for o in &sim.outcomes {
        let saved = b.prefill_s_with - o.prefill_s_with;
        let per_day = if sim.duration_s > 0.0 {
            o.bytes_written as f64 / sim.duration_s * 86_400.0 / 1e12
        } else {
            0.0
        };
        let policy = match o.policy {
            Some(Policy::Lru) => "lru",
            Some(Policy::PauseAware) => "pause-aware",
            None => "-",
        };
        let ms = |v: &[f64], q: f64| {
            if v.is_empty() {
                "-".to_string()
            } else {
                format!("{:+.0} ms", quantile(v, q) * 1000.0)
            }
        };
        let _ = writeln!(
            s,
            "{:<10} {:<12} {:>9} {:>16} {:>11} {:>11} {:>14} {:>8.1}",
            o.tier,
            policy,
            pct(o.computed_tokens() as f64, prompt),
            format!("{:.0} s {}", saved, pct(saved, b.prefill_s_with)),
            ms(&o.ttft_change_s, 0.5),
            ms(&o.ttft_change_s, 0.95),
            ms(&o.ttft_change_prefetch_s, 0.5),
            per_day
        );
    }
    let _ = writeln!(s);
    for line in [
        "computed: share of prompt tokens still computed with the tier.",
        "prefill saved: GPU prefill seconds saved, and their share of the run's prefill time.",
        "TTFT: change in time to first token for the requests that read from the tier, reading",
        "  when the request arrives (negative is faster; p95 is the slowest 5% of them), and",
        "  p50 if the read were prefetched during the pause. Queueing is not modelled.",
        "TB/day: bytes written to the tier, per day at this run's rate.",
    ] {
        let _ = writeln!(s, "{line}");
    }
    s
}
