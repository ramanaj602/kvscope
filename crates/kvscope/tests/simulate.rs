// SPDX-License-Identifier: MIT OR Apache-2.0
//! `kvscope simulate` against small hand-written traces.

use kvscope::analyze::analyze;
use kvscope::simulate::{simulate, Policy, PrefillCurve, SimConfig, TierSpec};
use kvscope_core::Cause;
use std::io::Cursor;

fn tier(name: &str, blocks: u64) -> TierSpec {
    // With 1 byte per token and 16-token blocks, a block is 16 bytes.
    TierSpec {
        name: name.into(),
        capacity_bytes: blocks * 16,
        read_bps: 16.0, // one block per second
        write_bps: 16.0,
    }
}

fn cfg(tiers: Vec<TierSpec>, policies: Vec<Policy>) -> SimConfig {
    SimConfig {
        tiers,
        policies,
        kv_bytes_per_token: 1,
        prefill: PrefillCurve::flat(16.0), // one block per second
        write_through: false,
    }
}

fn req(t: u64, s: u64, blocks: &[u64]) -> String {
    format!(
        r#"{{"kind":"request","t_us":{t},"session":{s},"replica":0,"blocks":{blocks:?},"block_size":16}}"#
    )
}
fn stored(t: u64, blocks: &[u64]) -> String {
    format!(r#"{{"kind":"block_stored","t_us":{t},"replica":0,"blocks":{blocks:?}}}"#)
}
fn removed(t: u64, blocks: &[u64]) -> String {
    format!(r#"{{"kind":"block_removed","t_us":{t},"replica":0,"blocks":{blocks:?}}}"#)
}
fn ev(kind: &str, t: u64, s: u64) -> String {
    format!(r#"{{"kind":"{kind}","t_us":{t},"session":{s}}}"#)
}

/// Session 7 builds three blocks, goes into a tool call, loses them, and
/// comes back with one more block.
fn tool_pause_trace() -> String {
    [
        req(10, 7, &[1, 2, 3]),
        stored(11, &[1, 2, 3]),
        ev("tool_start", 20, 7),
        removed(30, &[1, 2, 3]),
        ev("tool_end", 40, 7),
        req(41, 7, &[1, 2, 3, 4]),
        stored(42, &[1, 2, 3, 4]),
    ]
    .join("\n")
}

#[test]
fn an_empty_tier_matches_analyze() {
    let trace = tool_pause_trace();
    let a = analyze(Cursor::new(&trace)).unwrap();
    let sim = simulate(
        Cursor::new(&trace),
        &cfg(
            vec![tier("empty", 0)],
            vec![Policy::Lru, Policy::PauseAware],
        ),
    )
    .unwrap();
    assert_eq!(sim.baseline.computed, a.total.computed);
    for o in &sim.outcomes {
        assert_eq!(o.computed, a.total.computed);
        assert_eq!(o.loaded_tokens(), 0);
        assert_eq!(o.bytes_written, 0);
    }
}

#[test]
fn a_tier_recovers_blocks_lost_in_a_tool_call() {
    let sim = simulate(
        Cursor::new(tool_pause_trace()),
        &cfg(vec![tier("cpu", 100)], vec![Policy::Lru]),
    )
    .unwrap();
    let base = &sim.baseline;
    assert_eq!(base.computed[Cause::ToolPause.index()], 48);
    let o = &sim.outcomes[0];
    assert_eq!(o.computed[Cause::ToolPause.index()], 0);
    assert_eq!(o.loaded[Cause::ToolPause.index()], 48);
    // Only the new block is still computed on the second request.
    assert_eq!(o.computed[Cause::Cold.index()], 48 + 16);
    assert_eq!(o.bytes_written, 48);
    assert_eq!(o.bytes_read, 48);
    // Reading three blocks takes 3 s and saves 3 s of prefill: no change
    // to time to first token, and 3 s faster with prefetch.
    assert_eq!(o.ttft_change_s, vec![0.0]);
    assert_eq!(o.ttft_change_prefetch_s, vec![-3.0]);
    assert!((base.prefill_s_with - o.prefill_s_with - 3.0).abs() < 1e-9);
}

/// Paused session 1's blocks are evicted first, then active session 2's.
/// A two-block tier can keep only one session's blocks.
fn contention_trace() -> String {
    [
        req(10, 1, &[1, 2]),
        stored(11, &[1, 2]),
        ev("user_wait_start", 12, 1),
        req(20, 2, &[11, 12]),
        stored(21, &[11, 12]),
        removed(30, &[1, 2]),
        removed(31, &[11, 12]),
        ev("user_wait_end", 40, 1),
        req(41, 1, &[1, 2]),
        stored(42, &[1, 2]),
    ]
    .join("\n")
}

#[test]
fn pause_aware_keeps_the_paused_session_lru_does_not() {
    let sim = simulate(
        Cursor::new(contention_trace()),
        &cfg(
            vec![tier("small", 2)],
            vec![Policy::Lru, Policy::PauseAware],
        ),
    )
    .unwrap();
    assert_eq!(sim.baseline.computed[Cause::UserWait.index()], 32);
    let lru = &sim.outcomes[0];
    let aware = &sim.outcomes[1];
    assert_eq!(lru.policy, Some(Policy::Lru));
    // LRU dropped session 1's older blocks to make room for session 2's.
    assert_eq!(lru.loaded_tokens(), 0);
    assert_eq!(lru.computed[Cause::UserWait.index()], 32);
    // Pause-aware dropped session 2's instead, and session 1 reads its back.
    assert_eq!(aware.loaded[Cause::UserWait.index()], 32);
    assert_eq!(aware.computed[Cause::UserWait.index()], 0);
}

#[test]
fn tiers_and_prefill_curves_parse() {
    let t: TierSpec = "ssd:2000:5:3".parse().unwrap();
    assert_eq!(t.capacity_bytes, 2_000_000_000_000);
    assert_eq!(t.read_bps, 5e9);
    assert!("ssd:2000:5".parse::<TierSpec>().is_err());
    assert!("ssd:2000:0:3".parse::<TierSpec>().is_err());
    let csv = "prompt_tokens,run,cold_ttft_ms,warm_ttft_ms,prefill_tokens_per_s\n\
               1000,0,1,1,100\n1000,1,1,1,300\n1000,2,1,1,200\n3000,0,1,1,400\n";
    let p = PrefillCurve::from_csv(Cursor::new(csv)).unwrap();
    assert_eq!(p.speed(500), 200.0); // median at 1000, flat below
    assert_eq!(p.speed(2000), 300.0); // halfway to 3000's 400
    assert_eq!(p.speed(9000), 400.0);
}

#[test]
fn write_through_writes_on_store_and_reads_the_same() {
    let mut c = cfg(vec![tier("cpu", 100)], vec![Policy::Lru]);
    c.write_through = true;
    let sim = simulate(Cursor::new(tool_pause_trace()), &c).unwrap();
    let o = &sim.outcomes[0];
    // Blocks 1-3 written when first stored, block 4 when stored later; the
    // re-store of 1-3 writes nothing new, and the eviction writes nothing.
    assert_eq!(o.bytes_written, 64);
    assert_eq!(o.loaded[Cause::ToolPause.index()], 48);
    assert_eq!(o.bytes_read, 48);
}
