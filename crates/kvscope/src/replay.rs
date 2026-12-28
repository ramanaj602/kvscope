// SPDX-License-Identifier: MIT OR Apache-2.0
//! The agent harness: replay recorded agent sessions against vLLM and write
//! a harness log for `merge`.
//!
//! Input is a file of traces in the WekaTrace layout that SemiAnalysis
//! publishes as cc-traces (one JSON trace per line). Each trace is a
//! Claude Code session: main-agent requests, and groups of subagent requests
//! that ran in parallel. A request has a start time `t`, a duration
//! `api_time`, an output length and the ids of its 64-token prompt blocks.
//!
//! # How pauses are replayed
//!
//! The traces record when each request started and how long it took, but
//! not what happened in between. A gap can be a tool running, the user
//! reading and typing, or both. So the harness applies these rules, which
//! `docs/harness.md` explains:
//!
//! - Each agent (the main agent, and each subagent) is its own session, and
//!   its gaps are measured from its own previous request, not from whichever
//!   request ran last.
//! - A gap between two requests of one subagent is a tool call: nobody types
//!   inside a subagent's loop.
//! - While subagents run, the main agent is in a tool call: it is waiting on
//!   its Task tool. The call ends when the last of them finishes.
//! - Any other main-agent gap, including what is left after the subagents
//!   finish, is a tool call if it is shorter than
//!   `user_wait_after`, and a wait on the user otherwise. These pauses are
//!   marked `"main":true` with their recorded length, so `merge
//!   --user-wait-after` can re-split them at another cutoff without another
//!   GPU run.
//!
//! Replay is closed loop, like the recording: each agent waits for its
//! previous response, then for the recorded gap, before sending its next
//! request. Gaps are replayed at their real length unless `max_gap` is set.

use crate::synth::{self, Recipe};
use anyhow::{bail, Context, Result};
use kvscope_core::{PauseKind, ReplicaId, SessionId};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::BufRead;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

/// One recorded model request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Req {
    /// Start, in seconds from the start of the session.
    pub t: f64,
    /// Output tokens.
    #[serde(default)]
    pub out: u32,
    /// Prompt block ids, in order.
    #[serde(default)]
    pub hash_ids: Vec<u64>,
    /// How long the request took, in seconds.
    #[serde(default)]
    pub api_time: f64,
    /// Prompt tokens after the last whole block, private to this request.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub tail: u32,
}

fn is_zero(x: &u32) -> bool {
    *x == 0
}

impl Req {
    fn end(&self) -> f64 {
        self.t + self.api_time.max(0.0)
    }
}

/// One entry of a trace's `requests`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Entry {
    /// A main-agent request (`n` normal, `s` streaming).
    #[serde(rename = "n", alias = "s")]
    Main(Req),
    /// One subagent's requests, in order.
    #[serde(rename = "subagent")]
    Subagent { requests: Vec<Req> },
}

/// One recorded session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    pub id: String,
    /// Traces with the same seed key get the same tokens for the same block
    /// ids. cc-traces' block ids are local to one trace, so by default the
    /// key is the trace's id; TraceBench's are shared across a window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_key: Option<String>,
    /// Every gap is a tool call (TraceBench: an episode is one user turn),
    /// so no user-wait cutoff applies.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tool_gaps_only: bool,
    /// Tokens per prompt block.
    #[serde(default = "default_block_size")]
    pub block_size: u32,
    pub requests: Vec<Entry>,
}

fn default_block_size() -> u32 {
    64
}

/// A step of a session: one main-agent request, or a group of subagents
/// that ran side by side.
#[derive(Debug, Clone, PartialEq)]
pub enum Stage {
    Main(Req),
    Group(Vec<Vec<Req>>),
}

impl Stage {
    /// Recorded start, in seconds.
    pub fn start(&self) -> f64 {
        match self {
            Stage::Main(r) => r.t,
            Stage::Group(g) => g
                .iter()
                .filter_map(|s| s.first().map(|r| r.t))
                .fold(f64::INFINITY, f64::min),
        }
    }
    /// Recorded end, in seconds.
    pub fn end(&self) -> f64 {
        match self {
            Stage::Main(r) => r.end(),
            Stage::Group(g) => g.iter().flatten().map(Req::end).fold(0.0, f64::max),
        }
    }
}

/// Split a trace into stages. Consecutive subagent entries ran side by side
/// (the converter only splits a run of subagent rows by subagent label), so
/// they form one group. Empty subagents are dropped.
pub fn stages(t: &Trace) -> Vec<Stage> {
    let mut out: Vec<Stage> = Vec::new();
    for e in &t.requests {
        match e {
            Entry::Main(r) => out.push(Stage::Main(r.clone())),
            Entry::Subagent { requests } if requests.is_empty() => {}
            Entry::Subagent { requests } => {
                let mut reqs = requests.clone();
                reqs.sort_by(|a, b| a.t.total_cmp(&b.t));
                match out.last_mut() {
                    Some(Stage::Group(g)) => g.push(reqs),
                    _ => out.push(Stage::Group(vec![reqs])),
                }
            }
        }
    }
    out
}

/// How a main-agent gap with no subagents in it is labelled.
pub fn main_gap_kind(gap_secs: f64, user_wait_after_secs: f64) -> PauseKind {
    if gap_secs >= user_wait_after_secs {
        PauseKind::User
    } else {
        PauseKind::Tool
    }
}

/// How requests are spread over replicas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Routing {
    /// Every request of a session goes to the same replica, with sessions
    /// assigned round-robin in the order they start.
    Sticky,
    /// Each request goes to a replica picked at random.
    Random,
}

/// Replay settings.
#[derive(Debug, Clone)]
pub struct ReplayConfig {
    /// vLLM base URLs (`http://host:8000`), one per replica, in replica order.
    pub endpoints: Vec<String>,
    pub model: String,
    /// Sessions replayed at once.
    pub concurrency: usize,
    /// Traces to skip at the start of the file, then the most to replay.
    pub skip: usize,
    pub limit: Option<usize>,
    pub routing: Routing,
    pub user_wait_after: Duration,
    /// Cap on every replayed gap. `None` replays real gaps.
    pub max_gap: Option<Duration>,
    /// Truncate prompts so prompt + output fits this many tokens.
    pub max_model_len: Option<u32>,
    pub token_range: (u32, u32),
    /// Start session slots this far apart, so they don't move in lockstep.
    pub stagger: Duration,
    /// Stop starting requests after this long, then let the ones in
    /// flight finish.
    pub duration: Option<Duration>,
    /// After `duration`, wait at most this long for requests in flight.
    pub drain: Duration,
    pub request_timeout: Duration,
    /// Multiply every replayed gap by this. 1.0 replays real pauses; 0.02
    /// divides them by 50, as some benchmarks do to keep clients busy.
    /// Anything but 1.0 changes what kvscope measures, and the log's
    /// `replay_meta` record says which scale a run used.
    pub pause_scale: f64,
}

/// What the replay did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReplayStats {
    pub sessions: u64,
    pub requests: u64,
    pub failed_requests: u64,
    pub prompt_tokens: u64,
    /// Prompt tokens cut by `max_model_len`.
    pub truncated_tokens: u64,
    pub tool_pauses: u64,
    pub user_waits: u64,
    /// Gaps shortened by `max_gap`.
    pub capped_gaps: u64,
    /// `duration` ran out and the replay stopped early.
    pub stopped_early: bool,
    /// Requests still running when the drain time ran out.
    pub abandoned_requests: u64,
    /// Time to first token and time to the last, in microseconds, over
    /// requests that succeeded.
    pub ttft_us: Percentiles,
    pub latency_us: Percentiles,
}

/// p50, p95 and p99 of a set of durations. All zero when the set is empty.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Percentiles {
    pub count: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
}

impl Percentiles {
    pub fn of(mut v: Vec<u64>) -> Self {
        if v.is_empty() {
            return Self::default();
        }
        v.sort_unstable();
        // Nearest rank.
        let at = |q: f64| v[((q * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1];
        Self {
            count: v.len() as u64,
            p50: at(0.50),
            p95: at(0.95),
            p99: at(0.99),
        }
    }
}

#[derive(Default)]
struct Counters {
    sessions: AtomicU64,
    requests: AtomicU64,
    failed_requests: AtomicU64,
    prompt_tokens: AtomicU64,
    truncated_tokens: AtomicU64,
    tool_pauses: AtomicU64,
    user_waits: AtomicU64,
    capped_gaps: AtomicU64,
    in_flight: AtomicU64,
    tail_keys: AtomicU64,
    rng: AtomicU64,
    ttft: Mutex<Vec<u64>>,
    latency: Mutex<Vec<u64>>,
}

impl Counters {
    fn snapshot(&self) -> ReplayStats {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        ReplayStats {
            sessions: g(&self.sessions),
            requests: g(&self.requests),
            failed_requests: g(&self.failed_requests),
            prompt_tokens: g(&self.prompt_tokens),
            truncated_tokens: g(&self.truncated_tokens),
            tool_pauses: g(&self.tool_pauses),
            user_waits: g(&self.user_waits),
            capped_gaps: g(&self.capped_gaps),
            stopped_early: false,
            abandoned_requests: g(&self.in_flight),
            ttft_us: Percentiles::of(self.ttft.lock().expect("poisoned").clone()),
            latency_us: Percentiles::of(self.latency.lock().expect("poisoned").clone()),
        }
    }
}

/// Microseconds since the Unix epoch: the clock vLLM stamps its KV events
/// with (`time.time()`), so harness and engine logs line up when they run on
/// the same host or on hosts kept in sync by NTP.
pub fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}

struct Ctx {
    cfg: ReplayConfig,
    http: reqwest::Client,
    log: mpsc::UnboundedSender<String>,
    n: Counters,
    /// Set when `duration` runs out: start nothing new.
    stop: watch::Sender<bool>,
}

impl Ctx {
    fn emit(&self, v: serde_json::Value) {
        // The writer only goes away once every session has ended.
        let _ = self.log.send(v.to_string());
    }

    fn pause_start(&self, session: SessionId, kind: PauseKind, main_gap: Option<f64>) {
        let kind_name = match kind {
            PauseKind::Tool => {
                self.n.tool_pauses.fetch_add(1, Ordering::Relaxed);
                "tool_start"
            }
            PauseKind::User => {
                self.n.user_waits.fetch_add(1, Ordering::Relaxed);
                "user_wait_start"
            }
        };
        let mut v = json!({"kind": kind_name, "t_us": now_us(), "session": session});
        if let Some(g) = main_gap {
            v["main"] = json!(true);
            v["gap_us"] = json!((g * 1e6).round() as u64);
        }
        self.emit(v);
    }

    fn pause_end(&self, session: SessionId, kind: PauseKind) {
        let k = match kind {
            PauseKind::Tool => "tool_end",
            PauseKind::User => "user_wait_end",
        };
        self.emit(json!({"kind": k, "t_us": now_us(), "session": session}));
    }

    fn stopped(&self) -> bool {
        *self.stop.borrow()
    }

    /// Sleep for a replayed gap; returns early if the replay is stopping.
    async fn sleep(&self, secs: f64) {
        let mut d = Duration::from_secs_f64(secs.max(0.0));
        if let Some(cap) = self.cfg.max_gap {
            if d > cap {
                d = cap;
                self.n.capped_gaps.fetch_add(1, Ordering::Relaxed);
            }
        }
        let d = d.mul_f64(self.cfg.pause_scale);
        if !d.is_zero() {
            let mut stop = self.stop.subscribe();
            tokio::select! {
                () = tokio::time::sleep(d) => {}
                _ = stop.wait_for(|s| *s) => {}
            }
        }
    }

    fn replica_for(&self, session: SessionId) -> ReplicaId {
        let n = self.cfg.endpoints.len() as u64;
        let pick = match self.cfg.routing {
            Routing::Sticky => sticky_pick(session),
            Routing::Random => {
                let mut s = self.n.rng.fetch_add(1, Ordering::Relaxed);
                splitmix(&mut s)
            }
        };
        (pick % n) as ReplicaId
    }

    /// Send one request and wait for its response.
    async fn send(&self, session: SessionId, seed: u64, block_tokens: u32, r: &Req) {
        if self.stopped() {
            return;
        }
        let out = r.out.max(1);
        let mut blocks = r.hash_ids.len();
        let mut tail = r.tail;
        if let Some(max) = self.cfg.max_model_len {
            let room = max.saturating_sub(out);
            let whole = blocks as u64 * u64::from(block_tokens);
            if whole + u64::from(tail) > u64::from(room) {
                // Keep the first blocks, where reuse happens; drop the tail.
                let fit = ((room / block_tokens.max(1)) as usize).min(blocks);
                self.n.truncated_tokens.fetch_add(
                    whole - fit as u64 * u64::from(block_tokens) + u64::from(tail),
                    Ordering::Relaxed,
                );
                blocks = fit;
                tail = 0;
            }
        }
        if blocks == 0 && tail == 0 {
            return;
        }
        let recipe = Recipe {
            seed,
            blocks: r.hash_ids[..blocks].to_vec(),
            block_tokens,
            token_lo: self.cfg.token_range.0,
            token_hi: self.cfg.token_range.1,
            tail,
            tail_key: if tail > 0 {
                self.n.tail_keys.fetch_add(1, Ordering::Relaxed) + 1
            } else {
                0
            },
        };
        let tokens = recipe.tokens();
        let replica = self.replica_for(session);
        self.n.requests.fetch_add(1, Ordering::Relaxed);
        self.n
            .prompt_tokens
            .fetch_add(tokens.len() as u64, Ordering::Relaxed);
        // Stamped before sending: vLLM stores the prompt's blocks while it
        // computes them, and the request must be classified before that.
        self.emit(json!({
            "kind": "prompt", "t_us": now_us(), "session": session, "replica": replica,
            "synth": recipe,
        }));
        let url = format!(
            "{}/v1/completions",
            self.cfg.endpoints[replica as usize].trim_end_matches('/')
        );
        // Streamed, so the first chunk marks the first token.
        let body = json!({
            "model": self.cfg.model, "prompt": tokens, "max_tokens": out,
            "min_tokens": out, "ignore_eos": true, "temperature": 0.0, "stream": true,
        });
        self.n.in_flight.fetch_add(1, Ordering::Relaxed);
        let sent = std::time::Instant::now();
        let sent_us = now_us();
        let (res, ttft) = stream(&self.http, &url, &body, self.cfg.request_timeout, sent).await;
        let latency = sent.elapsed();
        self.n.in_flight.fetch_sub(1, Ordering::Relaxed);
        let (ok, error) = match res {
            Ok(()) => (true, None),
            Err(e) => {
                let why = failure(&e, self.cfg.request_timeout);
                if self.n.failed_requests.load(Ordering::Relaxed) < 5 {
                    eprintln!("kvscope: request failed: {why}");
                }
                self.n.failed_requests.fetch_add(1, Ordering::Relaxed);
                (false, Some(why))
            }
        };
        let us = |d: Duration| d.as_micros() as u64;
        if ok {
            let ttft = ttft.unwrap_or(latency);
            self.n.ttft.lock().expect("poisoned").push(us(ttft));
            self.n.latency.lock().expect("poisoned").push(us(latency));
        }
        self.emit(json!({
            "kind": "response", "t_us": now_us(), "session": session, "replica": replica,
            "sent_us": sent_us, "ok": ok, "error": error,
            "ttft_us": ttft.map(us), "latency_us": us(latency),
            "prompt_tokens": tokens.len(), "output_tokens": out,
        }));
    }

    async fn subagent(&self, session: SessionId, seed: u64, bs: u32, delay: f64, reqs: Vec<Req>) {
        self.sleep(delay).await;
        let mut prev: Option<&Req> = None;
        for r in &reqs {
            if self.stopped() {
                break;
            }
            let gap = prev.map_or(0.0, |p| (r.t - p.end()).max(0.0));
            if gap > 0.0 {
                self.pause_start(session, PauseKind::Tool, None);
                self.sleep(gap).await;
                self.pause_end(session, PauseKind::Tool);
            }
            self.send(session, seed, bs, r).await;
            prev = Some(r);
        }
    }

    /// Replay one trace. `base` is the main agent's session id; subagents
    /// get `base + 1`, `base + 2`, ...
    async fn session(self: &Arc<Self>, t: Trace, base: SessionId) {
        self.n.sessions.fetch_add(1, Ordering::Relaxed);
        let seed = synth::seed_for(t.seed_key.as_deref().unwrap_or(&t.id));
        let bs = t.block_size;
        let cutoff = self.cfg.user_wait_after.as_secs_f64();
        let mut next_sub = base + 1;
        let mut prev_end: Option<f64> = None;
        let mut had_main = false;
        // An open main-agent pause that contains subagents.
        let mut task_pause = false;
        for stage in stages(&t) {
            if self.stopped() {
                break;
            }
            let delay = prev_end.map_or(0.0, |e| (stage.start() - e).max(0.0));
            match &stage {
                Stage::Group(group) => {
                    if had_main && !task_pause {
                        self.pause_start(base, PauseKind::Tool, None);
                        task_pause = true;
                    }
                    let mut set = JoinSet::new();
                    for reqs in group.clone() {
                        let me = Arc::clone(self);
                        let sid = next_sub;
                        next_sub += 1;
                        let d = prev_end.map_or(0.0, |e| (reqs[0].t - e).max(0.0));
                        set.spawn(async move { me.subagent(sid, seed, bs, d, reqs).await });
                    }
                    while set.join_next().await.is_some() {}
                }
                Stage::Main(r) => {
                    if task_pause {
                        self.pause_end(base, PauseKind::Tool);
                        task_pause = false;
                    }
                    if had_main && delay > 0.0 {
                        let (kind, mark) = if t.tool_gaps_only {
                            (PauseKind::Tool, None)
                        } else {
                            (main_gap_kind(delay, cutoff), Some(delay))
                        };
                        self.pause_start(base, kind, mark);
                        self.sleep(delay).await;
                        self.pause_end(base, kind);
                    } else {
                        self.sleep(delay).await;
                    }
                    self.send(base, seed, bs, r).await;
                    had_main = true;
                }
            }
            prev_end = Some(stage.end());
        }
        if task_pause {
            self.pause_end(base, PauseKind::Tool);
        }
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Send one streamed completions request and read it to the end. Returns
/// the outcome and, if any output arrived, the time from `sent` to its first
/// chunk: with vLLM, the end of the prompt's prefill.
pub(crate) async fn stream(
    http: &reqwest::Client,
    url: &str,
    body: &serde_json::Value,
    timeout: Duration,
    sent: std::time::Instant,
) -> (Result<(), reqwest::Error>, Option<Duration>) {
    let mut ttft = None;
    let res = async {
        let mut resp = http
            .post(url)
            .timeout(timeout)
            .json(body)
            .send()
            .await?
            .error_for_status()?;
        while let Some(chunk) = resp.chunk().await? {
            if ttft.is_none() && !chunk.is_empty() {
                ttft = Some(sent.elapsed());
            }
        }
        Ok(())
    }
    .await;
    (res, ttft)
}

/// Why a request failed, in words. reqwest reports a timeout that strikes
/// while the body streams as "error decoding response body"; say what
/// actually happened, and include the underlying causes.
pub(crate) fn failure(e: &reqwest::Error, timeout: Duration) -> String {
    let mut chain = Vec::new();
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        chain.push(s.to_string());
        src = s.source();
    }
    let timed_out = e.is_timeout()
        || chain
            .iter()
            .any(|c| c.contains("timed out") || c.contains("deadline"));
    if timed_out {
        format!(
            "timed out after {:.0} s (--request-timeout)",
            timeout.as_secs_f64()
        )
    } else if chain.is_empty() {
        e.to_string()
    } else {
        format!("{e}: {}", chain.join(": "))
    }
}

/// The replay's summary, as `kvscope replay` prints it.
pub fn render(s: &ReplayStats) -> String {
    let ms = |us: u64| us as f64 / 1000.0;
    let pct = |p: &Percentiles| {
        format!(
            "p50 {:.0} ms  p95 {:.0} ms  p99 {:.0} ms",
            ms(p.p50),
            ms(p.p95),
            ms(p.p99)
        )
    };
    let mut out = format!(
        "sessions          {}\nrequests          {} ({} failed)\nprompt tokens     {} ({} cut by --max-model-len)\npauses            {} tool, {} user wait ({} capped by --max-gap)\ntime to first token  {}\ntime to last token   {}\n",
        s.sessions, s.requests, s.failed_requests, s.prompt_tokens, s.truncated_tokens,
        s.tool_pauses, s.user_waits, s.capped_gaps, pct(&s.ttft_us), pct(&s.latency_us),
    );
    if s.stopped_early {
        out.push_str(&format!(
            "stopped at --duration; {} requests abandoned after --drain\n",
            s.abandoned_requests
        ));
    }
    out
}

/// Session ids per trace: room for this many subagents.
pub const SESSION_STRIDE: u64 = 1 << 20;

/// The sticky routing number of a session: its trace's position in the
/// replay plus its subagent number, so consecutive sessions (the ones that
/// run at the same time) go to different replicas, and a trace's subagents
/// spread out from their parent's replica. A hash of the session id would
/// not do: ids are multiples of [`SESSION_STRIDE`], and a multiplicative
/// hash of those pins runs of sessions to the same replica.
fn sticky_pick(session: SessionId) -> u64 {
    session / SESSION_STRIDE + session % SESSION_STRIDE
}

/// Replay traces from `traces` (one per line) and write the harness log to
/// `log`, one JSON record per line, in the order events happened.
pub async fn replay<R, W>(cfg: ReplayConfig, traces: R, mut log: W) -> Result<ReplayStats>
where
    R: BufRead + Send + 'static,
    W: std::io::Write + Send + 'static,
{
    if cfg.endpoints.is_empty() {
        bail!("no endpoints");
    }
    if cfg.token_range.0 >= cfg.token_range.1 {
        bail!("token range is empty");
    }
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    let writer = tokio::task::spawn_blocking(move || -> Result<W> {
        while let Some(line) = rx.blocking_recv() {
            writeln!(log, "{line}")?;
        }
        log.flush()?;
        Ok(log)
    });
    let ctx = Arc::new(Ctx {
        http: reqwest::Client::builder()
            .pool_max_idle_per_host(cfg.concurrency.max(1))
            .build()
            .context("building the HTTP client")?,
        cfg,
        log: tx,
        n: Counters::default(),
        stop: watch::channel(false).0,
    });
    let c = &ctx.cfg;
    ctx.emit(json!({
        "kind": "replay_meta", "t_us": now_us(), "kvscope": env!("CARGO_PKG_VERSION"),
        "model": c.model, "replicas": c.endpoints.len(), "concurrency": c.concurrency,
        "routing": format!("{:?}", c.routing).to_lowercase(),
        "user_wait_after_s": c.user_wait_after.as_secs_f64(),
        "max_gap_s": c.max_gap.map(|d| d.as_secs_f64()),
        "pause_scale": c.pause_scale, "max_model_len": c.max_model_len,
        "skip": c.skip, "limit": c.limit,
    }));

    // Traces are read lazily: a slot takes the next line when it is free.
    let source = Arc::new(Mutex::new((traces.lines(), 0usize, 0usize)));
    let mut slots = JoinSet::new();
    for slot in 0..ctx.cfg.concurrency.max(1) {
        let ctx = Arc::clone(&ctx);
        let source = Arc::clone(&source);
        slots.spawn(async move {
            ctx.sleep(ctx.cfg.stagger.as_secs_f64() * slot as f64).await;
            while !ctx.stopped() {
                let next = {
                    let mut g = source.lock().expect("trace reader poisoned");
                    let (lines, read, started) = &mut *g;
                    let mut found = None;
                    while found.is_none() {
                        if ctx.cfg.limit.is_some_and(|l| *started >= l) {
                            break;
                        }
                        match lines.next() {
                            None => break,
                            Some(line) => {
                                let line = line.context("reading traces")?;
                                *read += 1;
                                if *read <= ctx.cfg.skip || line.trim().is_empty() {
                                    continue;
                                }
                                let t: Trace = serde_json::from_str(&line)
                                    .with_context(|| format!("trace line {read}"))?;
                                *started += 1;
                                found = Some((t, *started as u64));
                            }
                        }
                    }
                    found
                };
                let Some((t, n)) = next else { break };
                ctx.session(t, n * SESSION_STRIDE).await;
            }
            anyhow::Ok(())
        });
    }

    // Run to the end, or until `duration`: then start nothing new and give
    // requests in flight up to `drain` to finish, so the last requests'
    // latencies and the engine's last evictions are not cut off.
    let deadline = ctx.cfg.duration.map(|d| tokio::time::Instant::now() + d);
    let mut stopped_early = false;
    loop {
        let next = match deadline {
            Some(at) if !stopped_early => tokio::select! {
                r = slots.join_next() => r,
                () = tokio::time::sleep_until(at) => {
                    stopped_early = true;
                    ctx.stop.send_replace(true);
                    eprintln!("kvscope: duration reached; letting requests in flight finish");
                    break;
                }
            },
            _ => slots.join_next().await,
        };
        match next {
            None => break,
            Some(r) => r.context("session slot panicked")??,
        }
    }
    if stopped_early {
        let drained = tokio::time::timeout(ctx.cfg.drain, async {
            while let Some(r) = slots.join_next().await {
                r.context("session slot panicked")??;
            }
            anyhow::Ok(())
        })
        .await;
        match drained {
            Ok(r) => r?,
            Err(_) => {
                slots.abort_all();
                while slots.join_next().await.is_some() {}
                eprintln!("kvscope: drain time ran out; abandoned requests still in flight");
            }
        }
    }
    let mut stats = ctx.n.snapshot();
    stats.stopped_early = stopped_early;
    drop(ctx);
    writer.await.context("log writer panicked")??;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = r#"{"id":"abc","models":["m"],"block_size":64,"hash_id_scope":"local","requests":[
      {"t":0.0,"type":"s","model":"m","in":128,"out":5,"hash_ids":[0,1],"api_time":1.0,"ttft":0.2},
      {"t":3.0,"type":"n","model":"m","in":192,"out":5,"hash_ids":[0,1,2],"api_time":1.0,"think_time":2.0},
      {"t":5.0,"type":"subagent","requests":[
        {"t":5.0,"type":"n","in":64,"out":1,"hash_ids":[0],"api_time":1.0},
        {"t":7.0,"type":"n","in":128,"out":1,"hash_ids":[0,9],"api_time":1.0}],"duration_ms":3000},
      {"t":5.5,"type":"subagent","requests":[
        {"t":5.5,"type":"n","in":64,"out":1,"hash_ids":[0],"api_time":0.5}]},
      {"t":200.0,"type":"n","model":"m","in":256,"out":5,"hash_ids":[0,1,2,3],"api_time":1.0}
    ]}"#;

    #[test]
    fn parses_weka_traces_and_groups_siblings() {
        let t: Trace = serde_json::from_str(TRACE).unwrap();
        let s = stages(&t);
        assert_eq!(s.len(), 4);
        assert!(matches!(&s[0], Stage::Main(r) if r.hash_ids == [0, 1]));
        match &s[2] {
            Stage::Group(g) => {
                assert_eq!(g.len(), 2, "consecutive subagents run side by side");
                assert_eq!(s[2].start(), 5.0);
                assert_eq!(s[2].end(), 8.0);
            }
            other => panic!("expected a group, got {other:?}"),
        }
    }

    #[test]
    fn percentiles_use_nearest_rank() {
        let p = Percentiles::of((1..=100).collect());
        assert_eq!((p.count, p.p50, p.p95, p.p99), (100, 50, 95, 99));
        assert_eq!(Percentiles::of(vec![]), Percentiles::default());
        assert_eq!(Percentiles::of(vec![7]).p99, 7);
    }

    #[test]
    fn main_gaps_split_at_the_cutoff() {
        assert_eq!(main_gap_kind(59.9, 60.0), PauseKind::Tool);
        assert_eq!(main_gap_kind(60.0, 60.0), PauseKind::User);
    }
}

#[cfg(test)]
mod sticky_tests {
    use super::*;

    #[test]
    fn consecutive_sessions_alternate_over_two_replicas() {
        let picks: Vec<u64> = (1..=8)
            .map(|n| sticky_pick(n * SESSION_STRIDE) % 2)
            .collect();
        assert_eq!(picks, [1, 0, 1, 0, 1, 0, 1, 0]);
    }

    #[test]
    fn any_four_consecutive_sessions_cover_four_replicas() {
        for start in 1..50u64 {
            let mut seen: Vec<u64> = (start..start + 4)
                .map(|n| sticky_pick(n * SESSION_STRIDE) % 4)
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, [0, 1, 2, 3]);
        }
    }

    #[test]
    fn subagents_spread_from_their_parent() {
        let base = 3 * SESSION_STRIDE;
        let picks: Vec<u64> = (0..3).map(|k| sticky_pick(base + k) % 2).collect();
        assert_eq!(picks, [1, 0, 1]);
    }
}
