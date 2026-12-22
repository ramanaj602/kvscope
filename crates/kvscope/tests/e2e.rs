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
