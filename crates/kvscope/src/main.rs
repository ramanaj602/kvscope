// SPDX-License-Identifier: MIT OR Apache-2.0
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use kvscope::{analyze, listen, merge};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Duration;

/// Find out why prompt tokens were recomputed.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Record one vLLM replica's KV-cache events to an engine log.
    ///
    /// Start vLLM with prefix caching and KV events on, for example:
    /// --kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq",
    /// "endpoint": "tcp://*:5557", "replay_endpoint": "tcp://*:5558"}'
    ListenVllm {
        /// Replica id written into each record.
        #[arg(long)]
        replica: u32,
        /// vLLM's event endpoint, e.g. tcp://127.0.0.1:5557
        #[arg(long)]
        endpoint: String,
        /// vLLM's replay endpoint, used to fill gaps and fetch events from
        /// before the listener started.
        #[arg(long)]
        replay: Option<String>,
        /// Topic to subscribe to (vLLM's `topic`, empty by default).
        #[arg(long, default_value = "")]
        topic: String,
        /// Engine log to write (appended to if it exists).
        #[arg(long)]
        out: PathBuf,
        /// Stop after this many seconds without an event.
        #[arg(long)]
        idle_exit_secs: Option<u64>,
        /// Stop after this many live messages.
        #[arg(long, hide = true)]
        max_messages: Option<u64>,
    },
    /// Merge engine logs and harness logs into one trace.
    Merge {
        /// Engine logs (from listen-vllm) and harness logs, in any order.
        inputs: Vec<PathBuf>,
        /// Trace to write.
        #[arg(long)]
        out: PathBuf,
        /// Block size for prompts whose replica has stored no blocks yet.
        #[arg(long, default_value_t = 16)]
        block_size: u32,
    },
    /// Classify a trace and print where prompt tokens went.
    Analyze {
        trace: PathBuf,
        /// Add a table with one row per session.
        #[arg(long)]
        per_session: bool,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
}

fn open(p: &PathBuf) -> Result<BufReader<File>> {
    Ok(BufReader::new(
        File::open(p).with_context(|| format!("opening {}", p.display()))?,
    ))
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::ListenVllm {
            replica,
            endpoint,
            replay,
            topic,
            out,
            idle_exit_secs,
            max_messages,
        } => {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&out)
                .with_context(|| format!("opening {}", out.display()))?;
            let cfg = listen::ListenConfig {
                replica,
                endpoint,
                replay,
                topic,
                max_messages,
                idle_timeout: idle_exit_secs.map(Duration::from_secs),
            };
            eprintln!(
                "kvscope: listening to replica {replica} at {}",
                cfg.endpoint
            );
            let stats = listen::listen(&cfg, &mut BufWriter::new(f)).await?;
            eprintln!("kvscope: stopped: {stats:?}");
        }
        Cmd::Merge {
            inputs,
            out,
            block_size,
        } => {
            let readers = inputs
                .iter()
                .map(|p| {
                    Ok((
                        p.display().to_string(),
                        Box::new(open(p)?) as Box<dyn std::io::BufRead>,
                    ))
                })
                .collect::<Result<_>>()?;
            let (events, stats) = merge::merge(readers, block_size)?;
            let mut w = BufWriter::new(
                File::create(&out).with_context(|| format!("creating {}", out.display()))?,
            );
            kvscope_core::write_trace(&mut w, &events)?;
            w.flush()?;
            eprintln!(
                "kvscope: wrote {} events to {}: {stats:?}",
                events.len(),
                out.display()
            );
        }
        Cmd::Analyze {
            trace,
            per_session,
            json,
        } => {
            let a = analyze::analyze(open(&trace)?)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&a)?);
            } else {
                print!("{}", analyze::render(&a, per_session));
            }
        }
    }
    Ok(())
}
