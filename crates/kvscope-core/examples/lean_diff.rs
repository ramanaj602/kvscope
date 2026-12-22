// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helper for the Rust-vs-Lean differential test (`scripts/lean-diffcheck.sh`).
//!
//! ```text
//! lean_diff gen <dir> <count> <seed>   write <count> random valid traces
//! lean_diff classify <trace>           print one line per request
//! ```
//!
//! The output format matches `proofs/Main.lean`, so the two can be diffed.

use kvscope_core::{read_trace, write_trace, Cause, Classifier, Event};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

/// xorshift64: deterministic, no dependencies.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn blocks(&mut self) -> Vec<u64> {
        (0..self.below(5)).map(|_| self.below(6)).collect()
    }
}

/// Same shape as the property tests: few blocks, replicas and sessions so
/// they collide often, and frequent equal timestamps.
fn gen_trace(rng: &mut Rng) -> Vec<Event> {
    let mut t = 0;
    let mut paused: [Option<bool>; 3] = [None; 3]; // Some(true) = user wait
    (0..rng.below(60))
        .map(|_| {
            t += rng.below(2);
            match rng.below(15) {
                0..=3 => Event::BlockStored {
                    t_us: t,
                    replica: rng.below(3) as u32,
                    blocks: rng.blocks(),
                },
                4..=6 => Event::BlockRemoved {
                    t_us: t,
                    replica: rng.below(3) as u32,
                    blocks: rng.blocks(),
                },
                7 => Event::AllBlocksCleared {
                    t_us: t,
                    replica: rng.below(3) as u32,
                },
                8..=10 => {
                    let session = rng.below(3);
                    let p = &mut paused[session as usize];
                    match p.take() {
                        Some(false) => Event::ToolEnd { t_us: t, session },
                        Some(true) => Event::UserWaitEnd { t_us: t, session },
                        None if rng.below(2) == 0 => {
                            *p = Some(true);
                            Event::UserWaitStart { t_us: t, session }
                        }
                        None => {
                            *p = Some(false);
                            Event::ToolStart { t_us: t, session }
                        }
                    }
                }
                _ => Event::Request {
                    t_us: t,
                    session: rng.below(3),
                    replica: rng.below(3) as u32,
                    blocks: rng.blocks(),
                    block_size: 4,
                    tail_tokens: rng.below(4) as u32,
                },
            }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("gen") if args.len() == 5 => {
            let dir = Path::new(&args[2]);
            let count: usize = args[3].parse()?;
            let mut rng = Rng(args[4].parse::<u64>()? | 1);
            for k in 0..count {
                let out = BufWriter::new(File::create(dir.join(format!("trace-{k:05}.jsonl")))?);
                write_trace(out, &gen_trace(&mut rng))?;
            }
        }
        Some("classify") if args.len() == 3 => {
            let mut c = Classifier::new();
            for e in read_trace(BufReader::new(File::open(&args[2])?)) {
                if let Some(r) = c.observe(&e?)? {
                    // Causes in rule order: cold, wrong_replica, tool_pause,
                    // user_wait, capacity (the same order as proofs/Main.lean).
                    let computed: Vec<String> = Cause::ALL
                        .iter()
                        .map(|&x| r.computed_for(x).to_string())
                        .collect();
                    println!(
                        "{{\"index\":{},\"hit_tokens\":{},\"computed\":[{}]}}",
                        r.index,
                        r.hit_tokens,
                        computed.join(",")
                    );
                }
            }
        }
        _ => {
            eprintln!("usage: lean_diff gen <dir> <count> <seed> | lean_diff classify <trace>");
            std::process::exit(2);
        }
    }
    Ok(())
}
