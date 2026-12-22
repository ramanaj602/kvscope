// SPDX-License-Identifier: MIT OR Apache-2.0
//! One small hand-written scenario per rule, plus trace I/O and errors.

use kvscope_core::{
    read_trace, write_trace, Cause, Classifier, Event, PauseKind, RequestReport, TraceError,
};

const BS: u32 = 16;

fn stored(t: u64, r: u32, b: &[u64]) -> Event {
    Event::BlockStored {
        t_us: t,
        replica: r,
        blocks: b.to_vec(),
    }
}
fn removed(t: u64, r: u32, b: &[u64]) -> Event {
    Event::BlockRemoved {
        t_us: t,
        replica: r,
        blocks: b.to_vec(),
    }
}
fn req(t: u64, s: u64, r: u32, b: &[u64], tail: u32) -> Event {
    Event::Request {
        t_us: t,
        session: s,
        replica: r,
        blocks: b.to_vec(),
        block_size: BS,
        tail_tokens: tail,
    }
}
fn user_wait(t: u64, s: u64, start: bool) -> Event {
    if start {
        Event::UserWaitStart {
            t_us: t,
            session: s,
        }
    } else {
        Event::UserWaitEnd {
            t_us: t,
            session: s,
        }
    }
}

fn tool(t: u64, s: u64, start: bool) -> Event {
    if start {
        Event::ToolStart {
            t_us: t,
            session: s,
        }
    } else {
        Event::ToolEnd {
            t_us: t,
            session: s,
        }
    }
}

/// Run a trace, return the report of its last event (a request).
fn last_report(events: &[Event]) -> RequestReport {
    let mut c = Classifier::new();
    let mut last = None;
    for e in events {
        last = c.observe(e).unwrap();
    }
    last.expect("last event should be a request")
}

fn tokens(r: &RequestReport, c: Cause) -> u64 {
    r.computed_for(c)
}

#[test]
fn never_seen_is_cold_and_tail_is_cold() {
    let r = last_report(&[req(0, 1, 0, &[1, 2], 5)]);
    assert_eq!(r.hit_tokens, 0);
    assert_eq!(tokens(&r, Cause::Cold), 2 * 16 + 5);
    assert_eq!(r.tail_tokens, 5, "the tail is reported on its own too");
    assert_eq!(r.total_tokens(), 37);
}

#[test]
fn cached_prefix_is_a_hit() {
    let r = last_report(&[stored(0, 0, &[1, 2]), req(1, 1, 0, &[1, 2, 3], 0)]);
    assert_eq!(r.hit_tokens, 32);
    assert_eq!(tokens(&r, Cause::Cold), 16);
}

#[test]
fn cached_on_another_replica_is_wrong_replica() {
    let r = last_report(&[stored(0, 1, &[1]), req(1, 1, 0, &[1], 0)]);
    assert_eq!(tokens(&r, Cause::WrongReplica), 16);
}

#[test]
fn evicted_during_own_tool_call_is_tool_pause() {
    let r = last_report(&[
        stored(0, 0, &[1]),
        tool(10, 7, true),
        removed(15, 0, &[1]),
        tool(20, 7, false),
        req(21, 7, 0, &[1], 0),
    ]);
    assert_eq!(tokens(&r, Cause::ToolPause), 16);
}

#[test]
fn evicted_during_someone_elses_tool_call_is_capacity() {
    let r = last_report(&[
        stored(0, 0, &[1]),
        tool(10, 8, true),
        removed(15, 0, &[1]),
        tool(20, 8, false),
        req(21, 7, 0, &[1], 0),
    ]);
    assert_eq!(tokens(&r, Cause::Capacity), 16);
}

#[test]
fn eviction_at_tool_end_is_not_in_the_pause() {
    // Pauses are [start, end): an eviction at exactly `end` is capacity.
    let r = last_report(&[
        stored(0, 0, &[1]),
        tool(10, 7, true),
        tool(15, 7, false),
        removed(15, 0, &[1]),
        req(21, 7, 0, &[1], 0),
    ]);
    assert_eq!(tokens(&r, Cause::Capacity), 16);
}

#[test]
fn cache_reset_counts_as_removal() {
    let r = last_report(&[
        stored(0, 0, &[1, 2]),
        tool(5, 7, true),
        Event::AllBlocksCleared {
            t_us: 6,
            replica: 0,
        },
        tool(9, 7, false),
        req(10, 7, 0, &[1, 2], 0),
    ]);
    assert_eq!(tokens(&r, Cause::ToolPause), 32);
}

#[test]
fn removing_a_block_not_held_is_not_an_eviction() {
    // Block 1 is removed from replica 1, which never held it: the real
    // eviction (from replica 0, outside any pause) is what counts.
    let r = last_report(&[
        stored(0, 0, &[1]),
        removed(2, 0, &[1]),
        tool(10, 7, true),
        removed(15, 1, &[1]),
        tool(20, 7, false),
        req(21, 7, 0, &[1], 0),
    ]);
    assert_eq!(tokens(&r, Cause::Capacity), 16);
}

#[test]
fn blocks_after_a_miss_inherit_its_cause() {
    // 1 hit, 2 evicted in the pause, 3 still cached but unusable after the
    // miss: 2 and 3 are both tool_pause. 4 was never seen: cold.
    let r = last_report(&[
        stored(0, 0, &[1, 2, 3]),
        tool(10, 7, true),
        removed(11, 0, &[2]),
        tool(20, 7, false),
        req(21, 7, 0, &[1, 2, 3, 4], 0),
    ]);
    assert_eq!(r.hit_tokens, 16);
    assert_eq!(tokens(&r, Cause::ToolPause), 32);
    assert_eq!(tokens(&r, Cause::Cold), 16);
}

#[test]
fn trace_round_trips_through_json_lines() {
    let events = vec![
        stored(0, 0, &[1]),
        tool(1, 7, true),
        tool(2, 7, false),
        Event::AllBlocksCleared {
            t_us: 3,
            replica: 0,
        },
        req(4, 7, 0, &[1], 3),
    ];
    let mut buf = Vec::new();
    write_trace(&mut buf, &events).unwrap();
    let back: Vec<Event> = read_trace(&buf[..]).collect::<Result<_, _>>().unwrap();
    assert_eq!(back, events);
}

#[test]
fn documented_example_parses() {
    let text = r#"
{"kind":"tool_start","t_us":1000,"session":7}
{"kind":"block_removed","t_us":1500,"replica":0,"blocks":[42]}
{"kind":"tool_end","t_us":2000,"session":7}
{"kind":"request","t_us":2100,"session":7,"replica":0,"blocks":[42,43],"block_size":16,"tail_tokens":5}
"#;
    let events: Vec<Event> = read_trace(text.as_bytes())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(events.len(), 4);
}

// user_wait was added after research on public agent traces showed that
// waits for the user are the longest pauses in real agent workloads (see
// `Cause::UserWait` and docs/classification.md).

#[test]
fn evicted_while_waiting_on_the_user_is_user_wait() {
    let r = last_report(&[
        stored(0, 0, &[1]),
        user_wait(10, 7, true),
        removed(15, 0, &[1]),
        user_wait(20, 7, false),
        req(21, 7, 0, &[1], 0),
    ]);
    assert_eq!(tokens(&r, Cause::UserWait), 16);
    assert_eq!(tokens(&r, Cause::ToolPause), 0);
}

#[test]
fn another_sessions_user_wait_is_capacity() {
    let r = last_report(&[
        stored(0, 0, &[1]),
        user_wait(10, 8, true),
        removed(15, 0, &[1]),
        req(21, 7, 0, &[1], 0),
    ]);
    assert_eq!(tokens(&r, Cause::Capacity), 16);
}

#[test]
fn a_tool_call_after_a_user_wait_is_told_apart() {
    // Block 1 evicted while waiting on the user, block 2 later during a
    // tool call. Each missed block takes its own cause (only blocks still
    // cached after a miss inherit the first miss's cause), so one request
    // reports both kinds of pause.
    let events = [
        stored(0, 0, &[1, 2]),
        user_wait(1, 7, true),
        removed(2, 0, &[1]),
        user_wait(3, 7, false),
        tool(4, 7, true),
        removed(5, 0, &[2]),
        tool(6, 7, false),
    ];
    let both = last_report(&[&events[..], &[req(7, 7, 0, &[1, 2], 0)]].concat());
    assert_eq!(tokens(&both, Cause::UserWait), 16);
    assert_eq!(tokens(&both, Cause::ToolPause), 16);
    let second = last_report(&[&events[..], &[req(7, 7, 0, &[2], 0)]].concat());
    assert_eq!(tokens(&second, Cause::ToolPause), 16);
}

#[test]
fn pauses_do_not_overlap() {
    let mut c = Classifier::new();
    c.observe(&tool(0, 7, true)).unwrap();
    assert!(matches!(
        c.observe(&user_wait(1, 7, true)),
        Err(TraceError::NestedPause { .. })
    ));
    assert!(matches!(
        c.observe(&user_wait(1, 7, false)),
        Err(TraceError::UnmatchedPauseEnd {
            kind: PauseKind::User,
            ..
        })
    ));
    c.observe(&tool(2, 7, false)).unwrap();
    c.observe(&user_wait(3, 7, true)).unwrap();
}

#[test]
fn bad_traces_are_rejected_without_changing_state() {
    let mut c = Classifier::new();
    c.observe(&tool(5, 7, true)).unwrap();
    assert!(matches!(
        c.observe(&tool(4, 1, true)),
        Err(TraceError::OutOfOrder { .. })
    ));
    assert!(matches!(
        c.observe(&tool(6, 7, true)),
        Err(TraceError::NestedPause { .. })
    ));
    assert!(matches!(
        c.observe(&tool(6, 8, false)),
        Err(TraceError::UnmatchedPauseEnd { .. })
    ));
    assert!(matches!(
        c.observe(&req(6, 7, 0, &[1], 16)),
        Err(TraceError::BadRequestShape { .. })
    ));
    // Still usable after the errors.
    c.observe(&tool(7, 7, false)).unwrap();
    let bad = read_trace("{\"kind\":\"nope\"}\n".as_bytes())
        .next()
        .unwrap();
    assert!(matches!(bad, Err(TraceError::Parse { line: 1, .. })));
}
