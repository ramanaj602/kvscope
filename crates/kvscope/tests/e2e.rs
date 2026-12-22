// SPDX-License-Identifier: MIT OR Apache-2.0
//! End to end: a fake vLLM speaking vLLM's wire protocol (PUB socket +
//! ROUTER replay socket, msgspec-style MessagePack) → `listen` → `merge`
//! with a harness log → classifier.
//!
//! The fake never sends batch 2 live. The listener only gets it through
//! replay, and the final numbers depend on it, so this also tests that gaps
//! are filled.

use bytes::Bytes;
use kvscope::vllm::encode;
use kvscope::{analyze, listen, merge};
use kvscope_core::Cause;
use std::io::BufRead;
use std::time::Duration;
use zeromq::{PubSocket, RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

fn msg(frames: Vec<Bytes>) -> ZmqMessage {
    ZmqMessage::try_from(frames).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn listen_replay_merge_classify() {
    // Batches as vLLM would publish them (seq, payload). Block size 2.
    let batches: Vec<(u64, Vec<u8>)> = vec![
        (
            0,
            encode::batch(
                1.0,
                vec![encode::stored(&[100, 101], None, &[1, 2, 3, 4], 2)],
            ),
        ),
        (1, encode::batch(2.0, vec![encode::removed(&[101])])),
        (
            2,
            encode::batch(2.2, vec![encode::stored(&[200], Some(101), &[7, 8], 2)]),
        ),
        (3, encode::batch(2.9, vec![])),
    ];

    let mut publ = PubSocket::new();
    let ep = publ.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
    let mut router = RouterSocket::new();
    let replay_ep = router.bind("tcp://127.0.0.1:0").await.unwrap().to_string();

    // Replay server: [id, "", start] -> every batch >= start, then END_SEQ.
    let buffered = batches.clone();
    tokio::spawn(async move {
        loop {
            let req = router.recv().await.unwrap().into_vec();
            let (id, start) = (
                req[0].clone(),
                u64::from_be_bytes(req[2][..].try_into().unwrap()),
            );
            for (seq, p) in buffered.iter().filter(|(s, _)| *s >= start) {
                let f = vec![
                    id.clone(),
                    Bytes::new(),
                    Bytes::new(),
                    Bytes::copy_from_slice(&seq.to_be_bytes()),
                    Bytes::from(p.clone()),
                ];
                router.send(msg(f)).await.unwrap();
            }
            let end = vec![
                id,
                Bytes::new(),
                Bytes::new(),
                Bytes::copy_from_slice(&(-1i64).to_be_bytes()),
                Bytes::new(),
            ];
            router.send(msg(end)).await.unwrap();
        }
    });

    // Publisher: batches 0, 1 and 3 live (never 2), then keep repeating 3,
    // as a late subscriber can miss the first sends.
    let live: Vec<_> = batches.iter().filter(|(s, _)| *s != 2).cloned().collect();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let frame = |seq: u64, p: &Vec<u8>| {
            msg(vec![
                Bytes::new(),
                Bytes::copy_from_slice(&seq.to_be_bytes()),
                Bytes::from(p.clone()),
            ])
        };
        for (seq, p) in &live {
            publ.send(frame(*seq, p)).await.unwrap();
        }
        loop {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let (seq, p) = live.last().unwrap();
            publ.send(frame(*seq, p)).await.unwrap();
        }
    });

    let cfg = listen::ListenConfig {
        replica: 0,
        endpoint: ep,
        replay: Some(replay_ep),
        topic: String::new(),
        max_messages: Some(6),
        idle_timeout: Some(Duration::from_secs(5)),
    };
    let mut engine_log = Vec::new();
    let stats = tokio::time::timeout(
        Duration::from_secs(20),
        listen::listen(&cfg, &mut engine_log),
    )
    .await
    .expect("listener finished")
    .unwrap();
    assert_eq!(
        stats.batches, 4,
        "all four batches, batch 2 by replay: {stats:?}"
    );
    assert_eq!(stats.missing, 0);

    let harness = r#"
{"kind":"tool_start","t_us":1500000,"session":7}
{"kind":"tool_end","t_us":2500000,"session":7}
{"kind":"prompt","t_us":3000000,"session":7,"replica":0,"token_ids":[1,2,3,4,7,8,9]}
"#;
    let inputs: Vec<(String, Box<dyn BufRead>)> = vec![
        ("engine".into(), Box::new(std::io::Cursor::new(engine_log))),
        (
            "harness".into(),
            Box::new(std::io::Cursor::new(harness.as_bytes().to_vec())),
        ),
    ];
    let (events, mstats) = merge::merge(inputs, 16).unwrap();
    assert_eq!(
        mstats.matched_blocks, 3,
        "all three prompt blocks found by token chain"
    );

    let mut trace = Vec::new();
    kvscope_core::write_trace(&mut trace, &events).unwrap();
    let a = analyze::analyze(&trace[..]).unwrap();
    // Block 100 is a hit. 101 was evicted during session 7's tool call;
    // 200 is still cached but comes after that miss, so it inherits
    // tool_pause. Without batch 2, 200's block would be unknown: cold.
    assert_eq!(a.total.hit_tokens, 2);
    assert_eq!(a.total.computed[Cause::ToolPause.index()], 4);
    assert_eq!(
        a.total.computed[Cause::Cold.index()],
        1,
        "only the partial tail"
    );
}

/// A fake vLLM replica: publishes `batches` live (repeating the last one so
/// a late subscriber still gets something) and serves them all on replay.
async fn fake_vllm(batches: Vec<(u64, Vec<u8>)>) -> (String, String) {
    let mut publ = PubSocket::new();
    let ep = publ.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
    let mut router = RouterSocket::new();
    let replay_ep = router.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
    let buffered = batches.clone();
    tokio::spawn(async move {
        loop {
            let req = router.recv().await.unwrap().into_vec();
            let (id, start) = (
                req[0].clone(),
                u64::from_be_bytes(req[2][..].try_into().unwrap()),
            );
            for (seq, p) in buffered.iter().filter(|(s, _)| *s >= start) {
                let f = vec![
                    id.clone(),
                    Bytes::new(),
                    Bytes::new(),
                    Bytes::copy_from_slice(&seq.to_be_bytes()),
                    Bytes::from(p.clone()),
                ];
                router.send(msg(f)).await.unwrap();
            }
            let end = vec![
                id,
                Bytes::new(),
                Bytes::new(),
                Bytes::copy_from_slice(&(-1i64).to_be_bytes()),
                Bytes::new(),
            ];
            router.send(msg(end)).await.unwrap();
        }
    });
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let frame = |seq: u64, p: &Vec<u8>| {
            msg(vec![
                Bytes::new(),
                Bytes::copy_from_slice(&seq.to_be_bytes()),
                Bytes::from(p.clone()),
            ])
        };
        for (seq, p) in &batches {
            publ.send(frame(*seq, p)).await.unwrap();
        }
        loop {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let (seq, p) = batches.last().unwrap();
            publ.send(frame(*seq, p)).await.unwrap();
        }
    });
    (ep, replay_ep)
}

async fn record(
    replica: u32,
    (endpoint, replay): (String, String),
    live_messages: u64,
) -> (Vec<u8>, kvscope::engine::Stats) {
    let cfg = listen::ListenConfig {
        replica,
        endpoint,
        replay: Some(replay),
        topic: String::new(),
        max_messages: Some(live_messages),
        idle_timeout: Some(Duration::from_secs(5)),
    };
    let mut log = Vec::new();
    let stats = tokio::time::timeout(Duration::from_secs(20), listen::listen(&cfg, &mut log))
        .await
        .expect("listener finished")
        .unwrap();
    (log, stats)
}

/// Kevin Zimmerman's experiment (vLLM 0.35, Qwen3.5-0.8B, two replicas),
/// scaled down: a hybrid model with three Mamba groups and one
/// full-attention group (group 3), Mamba stores with no hashes, the same
/// hashes in several groups, plus one undecodable event and one
/// undecodable batch. A prompt warmed on replica 0 and then sent to
/// replica 1 must come back as wrong_replica, its tail as cold.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hybrid_model_two_replicas_wrong_replica() {
    let blocks = [11, 12, 13, 14, 15];
    let tokens: Vec<u32> = (1..=20).collect(); // 5 blocks of 4
    let replica0 = vec![
        (
            0,
            encode::batch(
                1.0,
                vec![
                    encode::stored_without_hashes(0),
                    encode::stored_in_group(&blocks, None, &tokens, 4, 0, "mamba"),
                    encode::stored_in_group(&blocks, None, &tokens, 4, 3, "full_attention"),
                    encode::stored_in_group(&blocks, None, &tokens, 4, 1, "mamba"),
                    rmpv::Value::from("not an event"),
                ],
            ),
        ),
        (1, b"\xc1 not msgpack".to_vec()),
        (
            2,
            encode::batch(1.5, vec![encode::removed_in_group(&[11], 1)]),
        ),
        (3, encode::batch(1.9, vec![])),
    ];
    let replica1 = vec![(0, encode::batch(1.9, vec![]))];
    let (f0, f1) = (fake_vllm(replica0).await, fake_vllm(replica1).await);
    let ((log0, s0), (log1, _)) = tokio::join!(record(0, f0, 6), record(1, f1, 3));

    assert_eq!(s0.modelled_group, Some(3));
    assert_eq!(
        s0.batches, 4,
        "the bad batch still counts as received: {s0:?}"
    );
    assert_eq!(s0.missing, 0);
    assert_eq!(s0.malformed_events, 2, "one bad event, one bad batch");
    assert!(
        s0.skipped_group >= 4,
        "Mamba stores and the Mamba removal: {s0:?}"
    );

    // The harness stamps each prompt when it is sent, before vLLM's stores
    // for that prefill (Kevin's first finding).
    let harness = format!(
        "{}\n{}\n",
        format_args!(
            r#"{{"kind":"prompt","t_us":900000,"session":1,"replica":0,"token_ids":{:?}}}"#,
            [tokens.clone(), vec![21, 22, 23]].concat()
        ),
        format_args!(
            r#"{{"kind":"prompt","t_us":2000000,"session":2,"replica":1,"token_ids":{:?}}}"#,
            [tokens.clone(), vec![21, 22, 23]].concat()
        ),
    );
    let inputs: Vec<(String, Box<dyn BufRead>)> = vec![
        ("engine-0".into(), Box::new(std::io::Cursor::new(log0))),
        ("engine-1".into(), Box::new(std::io::Cursor::new(log1))),
        (
            "harness".into(),
            Box::new(std::io::Cursor::new(harness.into_bytes())),
        ),
    ];
    let (events, _) = merge::merge(inputs, 4).unwrap();
    let mut trace = Vec::new();
    kvscope_core::write_trace(&mut trace, &events).unwrap();
    let a = analyze::analyze(&trace[..]).unwrap();

    let warm = &a.by_session[&1];
    assert_eq!(
        (warm.hit_tokens, warm.computed[Cause::Cold.index()]),
        (0, 23),
        "warm-up: all cold"
    );
    let moved = &a.by_session[&2];
    assert_eq!(moved.hit_tokens, 0);
    assert_eq!(
        moved.computed[Cause::WrongReplica.index()],
        20,
        "5 blocks still on replica 0"
    );
    assert_eq!(moved.computed[Cause::Cold.index()], 3, "the uncached tail");
}
