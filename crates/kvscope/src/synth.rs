// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synthetic prompt tokens for replaying traces that record block hashes
//! instead of text.
//!
//! Public agent traces such as SemiAnalysis's cc-traces strip prompts and
//! keep only a list of block ids per request: equal ids mean equal content.
//! To replay one against a real engine, each id is turned into a fixed run
//! of token ids. The same `(seed, block id)` always gives the same tokens,
//! and different ids give different tokens, so the engine sees exactly the
//! prefix reuse the trace recorded.
//!
//! The harness writes the recipe (seed, block ids, range) into its log in
//! place of the tokens themselves, and `merge` regenerates them, so a log of
//! 100,000-token prompts stays small.

use serde::{Deserialize, Serialize};

/// How to rebuild a prompt's tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recipe {
    /// Per-trace seed. Block ids in these traces are local to one trace,
    /// so the seed keeps block 0 of one trace apart from block 0 of another.
    pub seed: u64,
    /// The trace's block ids, in prompt order.
    pub blocks: Vec<u64>,
    /// Tokens per trace block (64 in cc-traces).
    pub block_tokens: u32,
    /// Token ids are drawn from `token_lo..token_hi`.
    pub token_lo: u32,
    pub token_hi: u32,
}

impl Recipe {
    /// The prompt's token ids.
    pub fn tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.blocks.len() * self.block_tokens as usize);
        for &b in &self.blocks {
            push_block(
                &mut out,
                self.seed,
                b,
                self.block_tokens,
                self.token_lo,
                self.token_hi,
            );
        }
        out
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn push_block(out: &mut Vec<u32>, seed: u64, block: u64, n: u32, lo: u32, hi: u32) {
    let span = u64::from(hi.saturating_sub(lo).max(1));
    let mut state = seed ^ block.wrapping_mul(0xd6e8_feb8_6659_fd93);
    for _ in 0..n {
        out.push(lo + (splitmix64(&mut state) % span) as u32);
    }
}

/// A stable 64-bit seed for a trace id (FNV-1a).
pub fn seed_for(trace_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in trace_id.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipe(seed: u64, blocks: &[u64]) -> Recipe {
        Recipe {
            seed,
            blocks: blocks.to_vec(),
            block_tokens: 64,
            token_lo: 1000,
            token_hi: 31000,
        }
    }

    #[test]
    fn same_blocks_same_tokens_and_prefixes_line_up() {
        let a = recipe(7, &[0, 1, 2]).tokens();
        let b = recipe(7, &[0, 1, 5]).tokens();
        assert_eq!(a.len(), 192);
        assert_eq!(a[..128], b[..128]);
        assert_ne!(a[128..], b[128..]);
        assert!(a.iter().all(|&t| (1000..31000).contains(&t)));
    }

    #[test]
    fn seeds_keep_traces_apart() {
        assert_ne!(recipe(1, &[0]).tokens(), recipe(2, &[0]).tokens());
        assert_ne!(seed_for("a"), seed_for("b"));
    }
}
