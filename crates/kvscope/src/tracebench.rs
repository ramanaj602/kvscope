// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reading TraceBench Agentic workloads.
//!
//! [TraceBench](https://github.com/ParticleAI/tracebench) (Particle,
//! Apache-2.0) publishes 5,000 coding-agent episodes from production traffic
//! as 25 windows. Its format (`docs/FORMAT.md` there) is a window file,
//! `data/window-NNN.json.gz`, holding `[nodes, episodes]`:
//!
//! | Structure | Layout |
//! |---|---|
//! | Node | `[parent_index, additional_tokens]` |
//! | Episode | `[start_ms, turns]` |
//! | Turn | `[gap_ms, input_tokens, output_tokens, node_index]` |
//!
//! Nodes form a prefix tree, shared by every episode in the window: a
//! prompt is the path from the root to its node, in 64-token blocks, plus a
//! private tail of 0 to 63 tokens. A turn's gap is measured from the end of
//! the previous turn, and covers client work, tool execution and network
//! delay.
//!
//! Each episode starts at a user message and ends with a response that
//! calls no tool, so every gap inside one is a tool call: unlike cc-traces,
//! no cutoff is needed to tell tool calls from waits on the user, and there
//! are no waits on the user to measure.
//!
//! This module turns a window into [`Trace`]s for [`crate::replay`]: one per
//! episode, in order of their recorded start, sharing one token seed so a
//! prefix shared in the tree is the same tokens in every episode.

use crate::replay::{Entry, Req, Trace};
use anyhow::{bail, ensure, Context, Result};
use std::io::Read;
use std::path::Path;

/// TraceBench's block size.
pub const BLOCK_TOKENS: u32 = 64;

type Node = (i64, u64);
type Turn = (u64, u64, u64, i64);
type Episode = (u64, Vec<Turn>);

/// Read a window file (`.json.gz` or `.json`) into one trace per episode.
pub fn load_window(path: &Path) -> Result<Vec<Trace>> {
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let json = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut s = Vec::new();
        flate2::read::GzDecoder::new(&raw[..])
            .read_to_end(&mut s)
            .with_context(|| format!("decompressing {}", path.display()))?;
        s
    } else {
        raw
    };
    let (nodes, episodes): (Vec<Node>, Vec<Episode>) = serde_json::from_slice(&json)
        .with_context(|| format!("{} is not a TraceBench window", path.display()))?;
    let name = window_name(path);
    convert(&name, &nodes, &episodes).with_context(|| format!("in {}", path.display()))
}

/// `window-007` from `.../window-007.json.gz`.
fn window_name(path: &Path) -> String {
    let file = path
        .file_name()
        .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
    file.split('.').next().unwrap_or("window").to_owned()
}

/// Block id of block `k` of node `j`: unique within the window, and kept
/// clear of the high bit, which synthetic tails use.
fn block_id(node: usize, k: u64) -> u64 {
    ((node as u64 + 1) << 24) | k
}

/// Turn one window into traces.
pub fn convert(window: &str, nodes: &[Node], episodes: &[Episode]) -> Result<Vec<Trace>> {
    // Check the tree once: parents come first, segments are whole blocks.
    let mut depth_blocks = vec![0u64; nodes.len()];
    for (j, &(parent, add)) in nodes.iter().enumerate() {
        ensure!(
            add > 0 && add % u64::from(BLOCK_TOKENS) == 0,
            "node {j} adds {add} tokens, not a positive multiple of {BLOCK_TOKENS}"
        );
        ensure!(
            add / u64::from(BLOCK_TOKENS) < 1 << 24,
            "node {j} is too long"
        );
        let up = match parent {
            -1 => 0,
            p if p >= 0 && (p as usize) < j => depth_blocks[p as usize],
            p => bail!("node {j} has parent {p}, which does not come before it"),
        };
        depth_blocks[j] = up + add / u64::from(BLOCK_TOKENS);
    }
    let path = |node: i64| -> Vec<u64> {
        let mut chain = Vec::new();
        let mut at = node;
        while at >= 0 {
            chain.push(at as usize);
            at = nodes[at as usize].0;
        }
        let mut ids = Vec::new();
        for &j in chain.iter().rev() {
            let n = nodes[j].1 / u64::from(BLOCK_TOKENS);
            ids.extend((0..n).map(|k| block_id(j, k)));
        }
        ids
    };

    let mut order: Vec<usize> = (0..episodes.len()).collect();
    order.sort_by_key(|&i| (episodes[i].0, i));
    let mut out = Vec::with_capacity(episodes.len());
    for i in order {
        let (_, turns) = &episodes[i];
        let mut t = 0.0;
        let mut requests = Vec::with_capacity(turns.len());
        for (n, &(gap_ms, input, output, node)) in turns.iter().enumerate() {
            ensure!(
                node >= -1 && node < nodes.len() as i64,
                "episode {i} turn {n}: node {node} out of range"
            );
            let whole = if node < 0 {
                0
            } else {
                depth_blocks[node as usize]
            };
            let whole_tokens = whole * u64::from(BLOCK_TOKENS);
            ensure!(
                input >= whole_tokens && input - whole_tokens < u64::from(BLOCK_TOKENS),
                "episode {i} turn {n}: {input} input tokens don't fit node {node} ({whole_tokens} tokens) plus a tail under {BLOCK_TOKENS}"
            );
            if n > 0 {
                t += gap_ms as f64 / 1000.0;
            }
            requests.push(Entry::Main(Req {
                t,
                out: u32::try_from(output).context("output length")?,
                hash_ids: if node < 0 { Vec::new() } else { path(node) },
                // Gaps run from the end of one turn to the start of the
                // next, so turns take no recorded time of their own.
                api_time: 0.0,
                tail: (input - whole_tokens) as u32,
            }));
        }
        out.push(Trace {
            id: format!("tracebench-{window}-e{i:04}"),
            seed_key: Some(format!("tracebench-{window}")),
            tool_gaps_only: true,
            block_size: BLOCK_TOKENS,
            requests,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reqs(t: &Trace) -> Vec<&Req> {
        t.requests
            .iter()
            .map(|e| match e {
                Entry::Main(r) => r,
                Entry::Subagent { .. } => panic!("no subagents in TraceBench"),
            })
            .collect()
    }

    #[test]
    fn prompts_follow_the_shared_tree() {
        // Root 128 tokens (2 blocks); two branches of 64 and 192 tokens.
        let nodes = [(-1, 128), (0, 64), (0, 192)];
        let episodes = vec![
            // Starts later, so it is replayed second.
            (500, vec![(0, 200, 7, 1), (2_500, 330, 9, 2)]),
            (100, vec![(0, 40, 3, -1)]),
        ];
        let traces = convert("window-001", &nodes, &episodes).unwrap();
        assert_eq!(traces.len(), 2);
        assert_eq!(traces[0].id, "tracebench-window-001-e0001");
        assert!(traces
            .iter()
            .all(|t| t.tool_gaps_only && t.seed_key.as_deref() == Some("tracebench-window-001")));

        let short = reqs(&traces[0]);
        assert_eq!((short[0].hash_ids.len(), short[0].tail), (0, 40));

        let r = reqs(&traces[1]);
        let root = [block_id(0, 0), block_id(0, 1)];
        assert_eq!(r[0].hash_ids, [&root[..], &[block_id(1, 0)]].concat());
        assert_eq!(r[0].tail, 200 - 192);
        assert_eq!(r[1].hash_ids.len(), 5);
        assert_eq!(r[1].hash_ids[..2], root, "both share the root's blocks");
        assert_eq!(r[1].tail, 330 - 320);
        assert_eq!((r[0].t, r[1].t), (0.0, 2.5));
        assert_eq!(r[1].out, 9);
    }

    #[test]
    fn bad_windows_are_refused() {
        let ok = [(-1, 64)];
        assert!(convert("w", &[(-1, 60)], &[]).is_err(), "not whole blocks");
        assert!(
            convert("w", &[(1, 64), (-1, 64)], &[]).is_err(),
            "parent after child"
        );
        let ep = |input| vec![(0, vec![(0, input, 1, 0)])];
        assert!(convert("w", &ok, &ep(64 + 63)).is_ok());
        assert!(
            convert("w", &ok, &ep(64 + 64)).is_err(),
            "tail of a whole block"
        );
        assert!(convert("w", &ok, &ep(63)).is_err(), "shorter than its node");
    }

    #[test]
    fn reads_gzipped_window_files() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("kvscope-tb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("window-003.json.gz");
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(br#"[[[-1,64]],[[0,[[0,70,5,0],[1200,70,5,0]]]]]"#)
            .unwrap();
        std::fs::write(&path, gz.finish().unwrap()).unwrap();
        let t = load_window(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(t[0].id, "tracebench-window-003-e0000");
        assert_eq!(reqs(&t[0])[1].t, 1.2);
    }
}
