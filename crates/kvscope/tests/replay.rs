// SPDX-License-Identifier: MIT OR Apache-2.0
//! The harness against a fake vLLM completions endpoint: what it sends, and
//! the pauses it writes for `merge`.

use kvscope::replay::{self, ReplayConfig, Routing, SESSION_STRIDE};
use kvscope::{merge, synth};
use serde_json::Value;
use std::io::{BufReader, Cursor, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// A Claude Code session in cc-traces layout: two main requests 2 s apart,
/// two subagents side by side (one with a 1 s tool call inside), then a
/// main request 192 s after the subagents finish.
const TRACE: &str = r#"{"id":"abc","block_size":64,"requests":[{"t":0.0,"type":"s","in":128,"out":5,"hash_ids":[0,1],"api_time":1.0},{"t":3.0,"type":"n","in":192,"out":5,"hash_ids":[0,1,2],"api_time":1.0},{"t":5.0,"type":"subagent","requests":[{"t":5.0,"type":"n","in":64,"out":1,"hash_ids":[0],"api_time":1.0},{"t":7.0,"type":"n","in":128,"out":1,"hash_ids":[0,9],"api_time":1.0}]},{"t":5.5,"type":"subagent","requests":[{"t":5.5,"type":"n","in":64,"out":1,"hash_ids":[0],"api_time":0.5}]},{"t":200.0,"type":"n","in":256,"out":5,"hash_ids":[0,1,2,3],"api_time":1.0}]}"#;

/// Answers every completions request with `{}` after `delay`, and keeps
/// the bodies.
async fn fake_vllm_after(delay: Duration) -> (String, Arc<Mutex<Vec<Value>>>) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&bodies);
    tokio::spawn(async move {
        loop {
            let (mut s, _) = l.accept().await.unwrap();
            let seen = Arc::clone(&seen);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 65536];
                loop {
                    let n = s.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(h) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&buf[..h]).to_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .map_or(0, |v| v.trim().parse().unwrap());
                    if buf.len() < h + 4 + len {
                        continue;
                    }
                    assert!(head.starts_with("post /v1/completions"), "{head}");
                    let body: Value = serde_json::from_slice(&buf[h + 4..h + 4 + len]).unwrap();
                    seen.lock().unwrap().push(body);
                    tokio::time::sleep(delay).await;
                    let resp = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";
                    s.write_all(resp.as_bytes()).await.unwrap();
                    return;
                }
            });
        }
    });
    (url, bodies)
}

async fn fake_vllm() -> (String, Arc<Mutex<Vec<Value>>>) {
    fake_vllm_after(Duration::ZERO).await
}

fn config(url: String) -> ReplayConfig {
    ReplayConfig {
        endpoints: vec![url],
        model: "m".into(),
        concurrency: 2,
        skip: 0,
        limit: None,
        routing: Routing::Sticky,
        user_wait_after: Duration::from_secs(60),
        max_gap: None,
        max_model_len: None,
        token_range: (1000, 30000),
        stagger: Duration::ZERO,
        duration: None,
        drain: Duration::from_secs(10),
        request_timeout: Duration::from_secs(10),
        // 200 recorded seconds take 0.2 s.
        pause_scale: 0.001,
    }
}

#[derive(Clone)]
struct Shared(Arc<Mutex<Vec<u8>>>);
impl Write for Shared {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

async fn run(cfg: ReplayConfig, traces: String) -> (replay::ReplayStats, Vec<Value>, String) {
    let out = Shared(Arc::new(Mutex::new(Vec::new())));
    let stats = replay::replay(cfg, BufReader::new(Cursor::new(traces)), out.clone())
        .await
        .unwrap();
    let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
    let recs = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    (stats, recs, text)
}

/// The trace-relevant records of one session (responses left out).
fn kinds_for(recs: &[Value], session: u64) -> Vec<String> {
    recs.iter()
        .filter(|r| r["session"] == session && r["kind"] != "response")
        .map(|r| r["kind"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replays_a_session_with_its_pauses() {
    let (url, bodies) = fake_vllm().await;
    let (stats, recs, _) = run(config(url), format!("{TRACE}\n")).await;

    assert_eq!(stats.sessions, 1);
    assert_eq!(stats.requests, 6);
    assert_eq!(stats.failed_requests, 0);
    let main = SESSION_STRIDE;
    assert_eq!(
        kinds_for(&recs, main),
        [
            "prompt",
            "tool_start", // 2 s gap: a tool call
            "tool_end",
            "prompt",
            "tool_start", // waiting on the subagents (Task tool)
            "tool_end",
            "user_wait_start", // 192 s after they finish: the user
            "user_wait_end",
            "prompt",
        ]
    );
    // Subagent 1 has a tool call between its two requests; subagent 2 none.
    assert_eq!(
        kinds_for(&recs, main + 1),
        ["prompt", "tool_start", "tool_end", "prompt"]
    );
    assert_eq!(kinds_for(&recs, main + 2), ["prompt"]);

    // Only gaps judged on the main agent's own timing can be relabelled.
    let marked: Vec<_> = recs.iter().filter(|r| r["main"] == true).collect();
    assert_eq!(marked.len(), 2);
    assert_eq!(marked[0]["gap_us"], 2_000_000);
    assert_eq!(marked[1]["gap_us"], 192_000_000);

    // What vLLM got: token prompts that share prefixes as the trace did.
    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 6);
    let first = bodies
        .iter()
        .find(|b| b["prompt"].as_array().unwrap().len() == 128)
        .unwrap();
    let last = bodies
        .iter()
        .find(|b| b["prompt"].as_array().unwrap().len() == 256)
        .unwrap();
    assert_eq!(
        first["prompt"].as_array().unwrap()[..],
        last["prompt"].as_array().unwrap()[..128]
    );
    assert_eq!(last["max_tokens"], 5);
    assert_eq!(last["ignore_eos"], true);
    assert_eq!(last["stream"], true, "streamed, to time the first token");

    // The log starts with the settings, and every request has a response
    // record with its timing.
    assert_eq!(recs[0]["kind"], "replay_meta");
    assert_eq!(recs[0]["pause_scale"], 0.001);
    let responses: Vec<_> = recs.iter().filter(|r| r["kind"] == "response").collect();
    assert_eq!(responses.len(), 6);
    assert!(responses
        .iter()
        .all(|r| r["ok"] == true
            && r["ttft_us"].as_u64().unwrap() <= r["latency_us"].as_u64().unwrap()));
    assert_eq!(stats.ttft_us.count, 6);
    assert!(stats.ttft_us.p50 <= stats.ttft_us.p99);

    // Times rise within a session.
    for s in [main, main + 1] {
        let ts: Vec<u64> = recs
            .iter()
            .filter(|r| r["session"] == s)
            .map(|r| r["t_us"].as_u64().unwrap())
            .collect();
        assert!(ts.windows(2).all(|w| w[0] <= w[1]), "{ts:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_log_merges_and_can_be_split_at_another_cutoff() {
    let (url, _) = fake_vllm().await;
    let (_, recs, text) = run(config(url), format!("{TRACE}\n")).await;

    // The log's prompts expand to the tokens vLLM was sent.
    let p = recs.iter().find(|r| r["kind"] == "prompt").unwrap();
    let recipe: synth::Recipe = serde_json::from_value(p["synth"].clone()).unwrap();
    assert_eq!(recipe.tokens().len(), 128);

    let count = |cut: Option<u64>| {
        let input: Box<dyn std::io::BufRead> = Box::new(Cursor::new(text.clone()));
        let (events, _) = merge::merge_with(vec![("h".into(), input)], 16, cut).unwrap();
        let user = events
            .iter()
            .filter(|e| matches!(e, kvscope_core::Event::UserWaitStart { .. }))
            .count();
        let tool = events
            .iter()
            .filter(|e| matches!(e, kvscope_core::Event::ToolStart { .. }))
            .count();
        // Every merged trace still classifies.
        let mut c = kvscope_core::Classifier::new();
        for e in &events {
            c.observe(e).unwrap();
        }
        (tool, user)
    };
    assert_eq!(count(None), (3, 1), "as recorded, cutoff 60 s");
    assert_eq!(
        count(Some(1_000_000)),
        (2, 2),
        "cutoff 1 s: the 2 s gap is the user"
    );
    assert_eq!(
        count(Some(500_000_000)),
        (4, 0),
        "cutoff 500 s: no user waits"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn skip_limit_truncate_and_cap() {
    let (url, bodies) = fake_vllm().await;
    let other = TRACE.replace("\"abc\"", "\"def\"");
    let mut cfg = config(url);
    cfg.skip = 1;
    cfg.limit = Some(1);
    cfg.max_model_len = Some(133); // 2 blocks of 64 + 5 output tokens
    cfg.max_gap = Some(Duration::from_secs(10));
    let (stats, recs, _) = run(cfg, format!("{TRACE}\n\n{other}\n{TRACE}\n")).await;

    assert_eq!(stats.sessions, 1);
    assert_eq!(stats.capped_gaps, 1, "only the 192 s gap is over 10 s");
    // 192 + 256 token prompts lose 64 + 128 tokens.
    assert_eq!(stats.truncated_tokens, 192);
    let seed = synth::seed_for("def");
    assert!(recs
        .iter()
        .filter(|r| r["kind"] == "prompt")
        .all(|r| r["synth"]["seed"] == seed));
    assert!(bodies
        .lock()
        .unwrap()
        .iter()
        .all(|b| b["prompt"].as_array().unwrap().len() <= 128));
}

/// A long session: requests every 10 recorded seconds.
fn long_trace() -> String {
    let reqs: Vec<String> = (0..50)
        .map(|i| {
            format!(
                r#"{{"t":{t},"type":"n","in":64,"out":1,"hash_ids":[{i}],"api_time":0.0}}"#,
                t = i * 10
            )
        })
        .collect();
    format!(r#"{{"id":"long","requests":[{}]}}"#, reqs.join(","))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn at_the_deadline_requests_in_flight_finish() {
    // Each response takes 400 ms; the deadline lands while one is running.
    let (url, _) = fake_vllm_after(Duration::from_millis(400)).await;
    let mut cfg = config(url);
    cfg.pause_scale = 0.0;
    cfg.duration = Some(Duration::from_millis(600));
    let (stats, recs, _) = run(cfg, format!("{}\n", long_trace())).await;

    assert!(stats.stopped_early);
    assert_eq!(stats.abandoned_requests, 0);
    let prompts = recs.iter().filter(|r| r["kind"] == "prompt").count();
    let responses = recs.iter().filter(|r| r["kind"] == "response").count();
    assert_eq!(prompts, 2, "one finished, one in flight at the deadline");
    assert_eq!(
        responses, prompts,
        "the one in flight was allowed to finish"
    );
    assert!(recs.last().unwrap()["kind"] == "response");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn past_the_drain_time_requests_are_abandoned() {
    let (url, _) = fake_vllm_after(Duration::from_secs(5)).await;
    let mut cfg = config(url);
    cfg.duration = Some(Duration::from_millis(100));
    cfg.drain = Duration::from_millis(100);
    let started = std::time::Instant::now();
    let (stats, recs, _) = run(cfg, format!("{}\n", long_trace())).await;

    assert!(started.elapsed() < Duration::from_secs(3));
    assert!(stats.stopped_early);
    assert_eq!(stats.abandoned_requests, 1);
    assert_eq!(recs.iter().filter(|r| r["kind"] == "response").count(), 0);
    assert!(replay::render(&stats).contains("1 requests abandoned"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_cuts_a_long_pause_short() {
    // The second request is 10 recorded seconds away at full scale: the
    // deadline must not wait for it.
    let (url, _) = fake_vllm().await;
    let mut cfg = config(url);
    cfg.pause_scale = 1.0;
    cfg.duration = Some(Duration::from_millis(200));
    let started = std::time::Instant::now();
    let (stats, recs, _) = run(cfg, format!("{}\n", long_trace())).await;

    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(stats.requests, 1);
    // The pause it was in is closed, so the trace stays valid.
    let kinds = kinds_for(&recs, SESSION_STRIDE);
    assert_eq!(kinds, ["prompt", "tool_start", "tool_end"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tracebench_episodes_share_prefixes_and_pause_only_for_tools() {
    // A window: two episodes on one shared 128-token root, each turn with a
    // private tail; gaps of 2 s and 90 s, both tool calls by construction.
    let nodes = [(-1i64, 128u64), (0, 64), (0, 64)];
    let episodes = vec![
        (0u64, vec![(0u64, 200u64, 4u64, 1i64), (2_000, 200, 4, 1)]),
        (100, vec![(0, 130, 4, 0), (90_000, 250, 4, 2)]),
    ];
    let traces = kvscope::tracebench::convert("window-001", &nodes, &episodes).unwrap();
    let lines: String = traces
        .iter()
        .map(|t| serde_json::to_string(t).unwrap() + "\n")
        .collect();

    let (url, bodies) = fake_vllm().await;
    let (stats, recs, text) = run(config(url), lines).await;
    assert_eq!((stats.sessions, stats.requests), (2, 4));
    assert_eq!(
        (stats.tool_pauses, stats.user_waits),
        (2, 0),
        "90 s is still a tool call"
    );
    assert!(
        recs.iter().all(|r| r["main"].is_null()),
        "nothing for --user-wait-after to move"
    );

    let prompts: Vec<Vec<u64>> = bodies
        .lock()
        .unwrap()
        .iter()
        .map(|b| {
            b["prompt"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_u64().unwrap())
                .collect()
        })
        .collect();
    let mut lens: Vec<usize> = prompts.iter().map(Vec::len).collect();
    lens.sort_unstable();
    assert_eq!(lens, [130, 200, 200, 250]);
    // Every prompt starts with the same 128 root tokens, across episodes.
    assert!(prompts.iter().all(|p| p[..128] == prompts[0][..128]));
    // The two 200-token prompts share their blocks but not their tails.
    let two: Vec<_> = prompts.iter().filter(|p| p.len() == 200).collect();
    assert_eq!(two[0][..192], two[1][..192]);
    assert_ne!(two[0][192..], two[1][192..]);

    // Re-splitting at any cutoff changes nothing.
    let input: Box<dyn std::io::BufRead> = Box::new(Cursor::new(text));
    let (events, _) = merge::merge_with(vec![("h".into(), input)], 16, Some(1)).unwrap();
    assert!(!events
        .iter()
        .any(|e| matches!(e, kvscope_core::Event::UserWaitStart { .. })));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_past_its_timeout_is_named_and_counted() {
    // What happened on the L40S: requests queued past --request-timeout,
    // which reqwest reported only as "error decoding response body".
    let (url, _) = fake_vllm_after(Duration::from_secs(3)).await;
    let mut cfg = config(url);
    cfg.request_timeout = Duration::from_millis(300);
    cfg.limit = Some(1);
    let one =
        r#"{"id":"t","requests":[{"t":0,"type":"n","in":64,"out":1,"hash_ids":[1],"api_time":0}]}"#;
    let (stats, recs, text) = run(cfg, format!("{one}\n")).await;

    assert_eq!(stats.failed_requests, 1);
    let resp = recs.iter().find(|r| r["kind"] == "response").unwrap();
    assert_eq!(resp["ok"], false);
    let why = resp["error"].as_str().unwrap();
    assert!(why.starts_with("timed out after"), "{why}");

    let input: Box<dyn std::io::BufRead> = Box::new(Cursor::new(text));
    let (_, merged) = merge::merge_with(vec![("h".into(), input)], 16, None).unwrap();
    assert_eq!(merged.failed_requests, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_timeout_while_the_response_streams_is_named_too() {
    // Headers and a first chunk at once, then silence: the timeout strikes
    // mid-body, the case reqwest calls "error decoding response body".
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let (mut s, _) = l.accept().await.unwrap();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65536];
                let _ = s.read(&mut buf).await;
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {}\n\n";
                s.write_all(head.as_bytes()).await.unwrap();
                tokio::time::sleep(Duration::from_secs(3)).await;
            });
        }
    });
    let mut cfg = config(url);
    cfg.request_timeout = Duration::from_millis(400);
    cfg.limit = Some(1);
    let one =
        r#"{"id":"t","requests":[{"t":0,"type":"n","in":64,"out":1,"hash_ids":[1],"api_time":0}]}"#;
    let (stats, recs, _) = run(cfg, format!("{one}\n")).await;

    assert_eq!(stats.failed_requests, 1);
    let resp = recs.iter().find(|r| r["kind"] == "response").unwrap();
    let why = resp["error"].as_str().unwrap();
    assert!(why.starts_with("timed out after"), "{why}");
    assert!(
        resp["ttft_us"].as_u64().is_some(),
        "the first chunk did arrive"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn calibration_sends_each_prompt_cold_then_warm() {
    use kvscope::calibrate::{calibrate, CalibrateConfig};
    let (url, bodies) = fake_vllm().await;
    let cfg = CalibrateConfig {
        endpoint: url,
        model: "m".into(),
        lengths: vec![128, 200],
        repeats: 2,
        token_range: (1000, 30000),
        request_timeout: Duration::from_secs(10),
    };
    let mut seen = 0;
    let points = calibrate(&cfg, |_| seen += 1).await.unwrap();
    assert_eq!((points.len(), seen), (4, 4));
    // 200 rounds down to whole blocks.
    let lens: Vec<u32> = points.iter().map(|p| p.prompt_tokens).collect();
    assert_eq!(lens, [128, 128, 192, 192]);

    let prompts: Vec<Value> = bodies
        .lock()
        .unwrap()
        .iter()
        .map(|b| b["prompt"].clone())
        .collect();
    assert_eq!(prompts.len(), 8);
    for pair in prompts.chunks(2) {
        assert_eq!(pair[0], pair[1], "the warm request repeats the cold one");
    }
    let colds: Vec<&Value> = prompts.iter().step_by(2).collect();
    for (i, a) in colds.iter().enumerate() {
        for b in &colds[i + 1..] {
            assert_ne!(a[0], b[0], "every cold prompt is new from its first token");
        }
    }
}
