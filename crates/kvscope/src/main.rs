// SPDX-License-Identifier: MIT OR Apache-2.0
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use kvscope::{analyze, calibrate, listen, merge, replay, simulate, tracebench};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};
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
        /// Split the main-agent pauses `kvscope replay` recorded at this
        /// cutoff instead of the one it ran with: a gap of at least this many
        /// seconds is a wait on the user, a shorter one a tool call.
        #[arg(long)]
        user_wait_after: Option<f64>,
        /// Place each request where vLLM looked up the cache for it (at
        /// admission, the default) or where the harness sent it. They differ
        /// when requests wait in vLLM's queue.
        #[arg(long, value_enum, default_value_t = merge::At::Admission)]
        at: merge::At,
    },
    /// Measure vLLM's prefill speed at several prompt lengths, for the
    /// SSD-tier simulator.
    ///
    /// Sends each prompt cold (never seen) and then warm (a cache hit), one
    /// at a time, to an otherwise idle server, and writes a CSV of the times
    /// to first token. Run it with nothing else using the server.
    Calibrate {
        /// vLLM base URL, e.g. http://127.0.0.1:8000.
        #[arg(long)]
        endpoint: String,
        /// Model name as vLLM serves it.
        #[arg(long)]
        model: String,
        /// CSV to write.
        #[arg(long)]
        out: PathBuf,
        /// Prompt lengths, in tokens, comma-separated.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "8192,16384,32768,65536,98304,126976"
        )]
        lengths: Vec<u32>,
        /// Skip lengths that don't fit vLLM's --max-model-len.
        #[arg(long)]
        max_model_len: Option<u32>,
        /// Measurements per length.
        #[arg(long, default_value_t = 3)]
        repeats: u32,
        #[arg(long, value_parser = parse_range, default_value = "1000..30000")]
        token_range: (u32, u32),
        #[arg(long, default_value_t = 1800.0)]
        request_timeout: f64,
    },
    /// Replay recorded agent sessions against vLLM and write a harness log.
    ///
    /// Reads SemiAnalysis's cc-traces (one JSON trace per line) or a
    /// TraceBench window file, and sends their requests to vLLM's
    /// completions API with synthetic tokens that keep the recorded prefix
    /// reuse. See docs/harness.md for how gaps become tool calls and user
    /// waits.
    Replay {
        /// Traces: one JSON trace per line (cc-traces), or a TraceBench
        /// window file such as data/window-001.json.gz.
        #[arg(long)]
        traces: PathBuf,
        /// What --traces holds.
        #[arg(long, value_enum, default_value_t = TraceFormat::CcTraces)]
        format: TraceFormat,
        /// vLLM base URL, e.g. http://127.0.0.1:8000. Repeat once per
        /// replica, in replica-id order.
        #[arg(long = "endpoint", required = true)]
        endpoints: Vec<String>,
        /// Model name as vLLM serves it.
        #[arg(long)]
        model: String,
        /// Harness log to write.
        #[arg(long)]
        out: PathBuf,
        /// Sessions replayed at once.
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        /// Traces to skip at the start of the file.
        #[arg(long, default_value_t = 0)]
        skip: usize,
        /// Most traces to replay.
        #[arg(long)]
        limit: Option<usize>,
        /// How requests are spread over replicas.
        #[arg(long, value_enum, default_value_t = replay::Routing::Sticky)]
        routing: replay::Routing,
        /// A main-agent gap of at least this many seconds, with no subagents
        /// in it, is a wait on the user; a shorter one is a tool call.
        #[arg(long, default_value_t = 60.0)]
        user_wait_after: f64,
        /// Cap every replayed gap at this many seconds. Off by default:
        /// capping shortens the real pauses kvscope is meant to measure.
        #[arg(long)]
        max_gap: Option<f64>,
        /// vLLM's --max-model-len. Longer prompts keep their first blocks.
        #[arg(long)]
        max_model_len: Option<u32>,
        /// Synthetic token ids are drawn from LO..HI; keep HI under the
        /// model's vocabulary size.
        #[arg(long, value_parser = parse_range, default_value = "1000..30000")]
        token_range: (u32, u32),
        /// Start session slots this many seconds apart.
        #[arg(long, default_value_t = 0.0)]
        stagger: f64,
        /// Start no new requests after this many seconds, then let the ones
        /// in flight finish (up to --drain).
        #[arg(long)]
        duration: Option<f64>,
        /// After --duration, wait at most this many seconds for requests in
        /// flight before abandoning them.
        #[arg(long, default_value_t = 1800.0)]
        drain: f64,
        /// Give up on a request after this many seconds, counting the whole
        /// streamed response. Generous on purpose: with long prompts and many
        /// agents on one GPU, requests can queue for many minutes, and a
        /// slow request should count as slow, not as failed.
        #[arg(long, default_value_t = 1800.0)]
        request_timeout: f64,
        /// Multiply every replayed gap by this. 1.0 (the default) replays
        /// real pauses. Smaller values compress time the way some
        /// benchmarks do (0.02 divides pauses by 50); use it to measure what
        /// compression changes, not for published runs.
        #[arg(long, default_value_t = 1.0)]
        pause_scale: f64,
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
    /// Estimate what a CPU-memory or SSD tier under the GPU cache would
    /// have saved on a merged run.
    Simulate {
        trace: PathBuf,
        /// A tier to simulate, NAME:CAPACITY_GB:READ_GBPS:WRITE_GBPS per
        /// replica, repeatable. The default compares CPU memory with SSDs
        /// at three speeds.
        #[arg(long = "tier", default_values_t = default_tiers())]
        tiers: Vec<simulate::TierSpec>,
        /// Eviction policies for the tier, repeatable.
        #[arg(long = "policy", value_enum, default_values_t = [simulate::Policy::Lru, simulate::Policy::PauseAware])]
        policies: Vec<simulate::Policy>,
        /// `prefill.csv` from `kvscope calibrate`, for prefill time by prompt
        /// length. Without it, --prefill-tps is used for every prompt.
        #[arg(long)]
        prefill: Option<PathBuf>,
        /// Prefill speed when no --prefill file is given.
        #[arg(long, default_value_t = 10_000.0)]
        prefill_tps: f64,
        /// KV-cache bytes per token (the default is Qwen3-8B's).
        #[arg(long, default_value_t = simulate::QWEN3_8B_KV_BYTES_PER_TOKEN)]
        kv_bytes_per_token: u64,
        /// Write blocks to the tier when the GPU stores them, as vLLM's CPU
        /// offload does, instead of when the GPU evicts them.
        #[arg(long)]
        write_through: bool,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
}

fn default_tiers() -> Vec<simulate::TierSpec> {
    [
        "cpu:256:25:25",
        "ssd-2:2000:2:2",
        "ssd-5:2000:5:3",
        "ssd-10:2000:10:6",
    ]
    .iter()
    .map(|s| s.parse().expect("valid default tier"))
    .collect()
}

/// Trace formats `replay` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum TraceFormat {
    /// SemiAnalysis cc-traces (WekaTrace layout), one trace per line.
    CcTraces,
    /// A TraceBench Agentic window file: every gap is a tool call.
    Tracebench,
}

fn parse_range(s: &str) -> Result<(u32, u32), String> {
    let (lo, hi) = s.split_once("..").ok_or("expected LO..HI")?;
    let p = |x: &str| x.trim().parse::<u32>().map_err(|e| e.to_string());
    Ok((p(lo)?, p(hi)?))
}

fn secs(s: f64) -> Duration {
    Duration::from_secs_f64(s.max(0.0))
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
            user_wait_after,
            at,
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
            let cut = user_wait_after.map(|s| (s.max(0.0) * 1e6).round() as u64);
            let (events, stats) = merge::merge_at(readers, block_size, cut, at)?;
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
        Cmd::Calibrate {
            endpoint,
            model,
            out,
            lengths,
            max_model_len,
            repeats,
            token_range,
            request_timeout,
        } => {
            let lengths: Vec<u32> = lengths
                .into_iter()
                .filter(|&l| max_model_len.is_none_or(|m| l < m))
                .collect();
            let cfg = calibrate::CalibrateConfig {
                endpoint,
                model,
                lengths,
                repeats,
                token_range,
                request_timeout: secs(request_timeout),
            };
            let mut f = BufWriter::new(
                File::create(&out).with_context(|| format!("creating {}", out.display()))?,
            );
            writeln!(f, "{}", calibrate::CSV_HEADER)?;
            eprintln!("{}", calibrate::CSV_HEADER);
            let points =
                calibrate::calibrate(&cfg, |p| eprintln!("{}", calibrate::csv_row(p))).await?;
            for p in &points {
                writeln!(f, "{}", calibrate::csv_row(p))?;
            }
            f.flush()?;
            eprintln!(
                "kvscope: wrote {} measurements to {}",
                points.len(),
                out.display()
            );
        }
        Cmd::Replay {
            traces,
            format,
            endpoints,
            model,
            out,
            concurrency,
            skip,
            limit,
            routing,
            user_wait_after,
            max_gap,
            max_model_len,
            token_range,
            stagger,
            duration,
            drain,
            request_timeout,
            pause_scale,
        } => {
            let cfg = replay::ReplayConfig {
                endpoints,
                model,
                concurrency,
                skip,
                limit,
                routing,
                user_wait_after: secs(user_wait_after),
                max_gap: max_gap.map(secs),
                max_model_len,
                token_range,
                stagger: secs(stagger),
                duration: duration.map(secs),
                drain: secs(drain),
                request_timeout: secs(request_timeout),
                pause_scale,
            };
            let log = BufWriter::new(
                File::create(&out).with_context(|| format!("creating {}", out.display()))?,
            );
            let source: Box<dyn BufRead + Send> = match format {
                TraceFormat::CcTraces => Box::new(open(&traces)?),
                TraceFormat::Tracebench => {
                    let mut lines = Vec::new();
                    for t in tracebench::load_window(&traces)? {
                        serde_json::to_writer(&mut lines, &t)?;
                        lines.push(b'\n');
                    }
                    Box::new(Cursor::new(lines))
                }
            };
            let stats = replay::replay(cfg, source, log).await?;
            eprint!(
                "kvscope: wrote {}\n{}",
                out.display(),
                replay::render(&stats)
            );
            if stats.failed_requests > 0 {
                eprintln!(
                    "kvscope: warning: {} requests failed (see the response records). Their prompts are in the log, but vLLM may have computed only part of them before the replay gave up, so the run's recompute figures are approximate for those requests",
                    stats.failed_requests
                );
            }
        }
        Cmd::Simulate {
            trace,
            tiers,
            policies,
            prefill,
            prefill_tps,
            kv_bytes_per_token,
            write_through,
            json,
        } => {
            let prefill = match prefill {
                Some(p) => simulate::PrefillCurve::from_csv(open(&p)?)?,
                None => simulate::PrefillCurve::flat(prefill_tps),
            };
            let cfg = simulate::SimConfig {
                tiers,
                policies,
                kv_bytes_per_token,
                prefill,
                write_through,
            };
            let sim = simulate::simulate(open(&trace)?, &cfg)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&sim)?);
            } else {
                print!("{}", simulate::render(&sim));
            }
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
