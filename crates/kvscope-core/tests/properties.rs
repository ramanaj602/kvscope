// SPDX-License-Identifier: MIT OR Apache-2.0
//! Property tests: on random valid traces, the streaming classifier agrees
//! with the naive reference, and its reports satisfy the invariants the
//! Lean model proves (partition, conservation, tool_pause and user_wait
//! soundness).

use kvscope_core::reference;
use kvscope_core::{Cause, Classifier, Event, PauseKind};
use proptest::prelude::*;

/// Raw generator ops; `build` turns them into a valid trace.
#[derive(Debug, Clone)]
enum Op {
    Store(u32, Vec<u64>),
    Remove(u32, Vec<u64>),
    Clear(u32),
    /// Toggle a pause for a session; `true` means a user wait.
    Pause(u64, bool),
    Req(u64, u32, Vec<u64>, u32),
}

fn op() -> impl Strategy<Value = Op> {
    // Small alphabets so blocks, replicas and sessions collide often.
    let blocks = prop::collection::vec(0u64..6, 0..5);
    prop_oneof![
        4 => (0u32..3, blocks.clone()).prop_map(|(r, b)| Op::Store(r, b)),
        3 => (0u32..3, blocks.clone()).prop_map(|(r, b)| Op::Remove(r, b)),
        1 => (0u32..3).prop_map(Op::Clear),
        3 => (0u64..3, any::<bool>()).prop_map(|(s, user)| Op::Pause(s, user)),
        4 => (0u64..3, 0u32..3, blocks, 0u32..4).prop_map(|(s, r, b, t)| Op::Req(s, r, b, t)),
    ]
}

/// Time steps of 0 or 1 µs, so equal timestamps are common. `Pause(s, _)`
/// ends session `s`'s current pause if it has one, or else starts a tool
/// call or a user wait, which keeps every trace valid.
fn build(ops: Vec<(Op, bool)>) -> Vec<Event> {
    let mut t = 0;
    let mut paused: [Option<PauseKind>; 3] = [None; 3];
    ops.into_iter()
        .map(|(op, tick)| {
            t += u64::from(tick);
            match op {
                Op::Store(replica, blocks) => Event::BlockStored {
                    t_us: t,
                    replica,
                    blocks,
                },
                Op::Remove(replica, blocks) => Event::BlockRemoved {
                    t_us: t,
                    replica,
                    blocks,
                },
                Op::Clear(replica) => Event::AllBlocksCleared { t_us: t, replica },
                Op::Pause(session, user) => {
                    let p = &mut paused[session as usize];
                    match p.take() {
                        Some(PauseKind::Tool) => Event::ToolEnd { t_us: t, session },
                        Some(PauseKind::User) => Event::UserWaitEnd { t_us: t, session },
                        None if user => {
                            *p = Some(PauseKind::User);
                            Event::UserWaitStart { t_us: t, session }
                        }
                        None => {
                            *p = Some(PauseKind::Tool);
                            Event::ToolStart { t_us: t, session }
                        }
                    }
                }
                Op::Req(session, replica, blocks, tail_tokens) => Event::Request {
                    t_us: t,
                    session,
                    replica,
                    blocks,
                    block_size: 4,
                    tail_tokens,
                },
            }
        })
        .collect()
}

fn trace() -> impl Strategy<Value = Vec<Event>> {
    prop::collection::vec((op(), any::<bool>()), 0..60).prop_map(build)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 2000, ..ProptestConfig::default() })]

    #[test]
    fn classifier_matches_reference(events in trace()) {
        let mut c = Classifier::new();
        for (i, e) in events.iter().enumerate() {
            let report = c.observe(e).expect("generated traces are valid");
            let Event::Request { blocks, block_size, tail_tokens, .. } = e else {
                prop_assert!(report.is_none());
                continue;
            };
            let r = report.expect("requests produce a report");
            let bs = u64::from(*block_size);
            let per_block = reference::classify_at(&events, i);

            // Agreement with the reference, cause by cause.
            let mut expect = [0u64; Cause::COUNT];
            for c in per_block.iter().flatten() {
                expect[c.index()] += bs;
            }
            expect[Cause::Cold.index()] += u64::from(*tail_tokens);
            let hits = per_block.iter().filter(|c| c.is_none()).count() as u64;
            prop_assert_eq!(r.computed, expect);
            prop_assert_eq!(r.hit_tokens, hits * bs);

            // Conservation: every prompt token is a hit or has a cause.
            prop_assert_eq!(
                r.total_tokens(),
                blocks.len() as u64 * bs + u64::from(*tail_tokens)
            );

            // The tail is reported as given, and is part of cold.
            prop_assert_eq!(r.tail_tokens, u64::from(*tail_tokens));
            prop_assert!(r.tail_tokens <= r.computed_for(Cause::Cold));

            // Hits form a prefix.
            let first_miss = per_block.iter().position(Option::is_some).unwrap_or(per_block.len());
            prop_assert!(per_block[first_miss..].iter().all(Option::is_some));

            // tool_pause and user_wait soundness, stated without the
            // reference's cause rules: some earlier event removed a block of
            // this request from a replica while this session was in that
            // kind of pause.
            for kind in [PauseKind::Tool, PauseKind::User] {
                if r.computed_for(kind.cause()) > 0 {
                    let Event::Request { session, .. } = e else { unreachable!() };
                    let witnessed = events[..i].iter().enumerate().any(|(j, ev)| {
                        let removes = match ev {
                            Event::BlockRemoved { blocks: rb, .. } => rb.iter().any(|b| blocks.contains(b)),
                            Event::AllBlocksCleared { .. } => true,
                            _ => false,
                        };
                        removes && reference::paused(&events[..j], *session) == Some(kind)
                    });
                    prop_assert!(witnessed, "{:?} without a removal during that kind of pause", kind.cause());
                }
            }
        }
    }

    #[test]
    fn json_lines_round_trip(events in trace()) {
        let mut buf = Vec::new();
        kvscope_core::write_trace(&mut buf, &events).unwrap();
        let back: Vec<Event> = kvscope_core::read_trace(&buf[..]).collect::<Result<_, _>>().unwrap();
        prop_assert_eq!(back, events);
    }
}
