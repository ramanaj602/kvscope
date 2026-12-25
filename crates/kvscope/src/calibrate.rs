// SPDX-License-Identifier: MIT OR Apache-2.0
//! Measure how fast a vLLM server computes prompts, for the SSD-tier
//! simulator.
//!
//! Whether loading a paused session's cache back from SSD beats recomputing
//! it depends on two speeds: the disk's (measured separately) and the GPU's
//! prefill speed at that prompt length. Replay runs can't give the second
//! cleanly, because their times include queueing behind other agents. So
//! this sends prompts one at a time to an otherwise idle server:
//!
//! - **cold:** a prompt vLLM has never seen, so its whole prefill runs;
//!   the time to the first streamed token is the prefill time.
//! - **warm:** the same prompt again at once, so it is a cache hit; the
//!   time to first token is the fixed cost with nothing to compute.
//!
//! Prompts are synthetic tokens (see [`crate::synth`]) with a fresh seed per
//! prompt, so no cold prompt shares anything with an earlier one.

use crate::replay::{failure, now_us, stream};
use crate::synth::Recipe;
use anyhow::{bail, Result};
use serde_json::json;
use std::time::{Duration, Instant};

/// Calibration settings.
#[derive(Debug, Clone)]
pub struct CalibrateConfig {
    /// vLLM base URL.
    pub endpoint: String,
    pub model: String,
    /// Prompt lengths to measure, in tokens; each is rounded down to whole
    /// 64-token blocks.
    pub lengths: Vec<u32>,
    /// Cold and warm measurements per length.
    pub repeats: u32,
    pub token_range: (u32, u32),
    pub request_timeout: Duration,
}

/// One cold-then-warm measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub prompt_tokens: u32,
    pub run: u32,
    pub cold_ttft: Duration,
    pub warm_ttft: Duration,
}

impl Point {
    /// Prefill speed, tokens per second: the prompt over the cold time less
    /// the warm (fixed) time.
    pub fn prefill_tokens_per_s(&self) -> f64 {
        let work = self.cold_ttft.saturating_sub(self.warm_ttft).as_secs_f64();
        if work > 0.0 {
            f64::from(self.prompt_tokens) / work
        } else {
            f64::INFINITY
        }
    }
}

/// The CSV header [`csv_row`] matches.
pub const CSV_HEADER: &str = "prompt_tokens,run,cold_ttft_ms,warm_ttft_ms,prefill_tokens_per_s";

/// One CSV row.
pub fn csv_row(p: &Point) -> String {
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    format!(
        "{},{},{:.1},{:.1},{:.0}",
        p.prompt_tokens,
        p.run,
        ms(p.cold_ttft),
        ms(p.warm_ttft),
        p.prefill_tokens_per_s()
    )
}

/// Run the measurements, calling `each` as every point completes.
pub async fn calibrate(cfg: &CalibrateConfig, mut each: impl FnMut(&Point)) -> Result<Vec<Point>> {
    if cfg.lengths.is_empty() || cfg.repeats == 0 {
        bail!("nothing to measure");
    }
    let http = reqwest::Client::new();
    let url = format!("{}/v1/completions", cfg.endpoint.trim_end_matches('/'));
    // A seed nobody has used: this run's clock.
    let base = now_us();
    let mut out = Vec::new();
    for (i, &len) in cfg.lengths.iter().enumerate() {
        let blocks = len / 64;
        if blocks == 0 {
            bail!("prompt length {len} is under one 64-token block");
        }
        for run in 0..cfg.repeats {
            let recipe = Recipe {
                seed: base ^ ((i as u64) << 40) ^ (u64::from(run) << 20),
                blocks: (0..u64::from(blocks)).collect(),
                block_tokens: 64,
                token_lo: cfg.token_range.0,
                token_hi: cfg.token_range.1,
                tail: 0,
                tail_key: 0,
            };
            let body = json!({
                "model": cfg.model, "prompt": recipe.tokens(), "max_tokens": 1,
                "temperature": 0.0, "stream": true,
            });
            let cold = ttft(&http, &url, &body, cfg.request_timeout).await?;
            let warm = ttft(&http, &url, &body, cfg.request_timeout).await?;
            let p = Point {
                prompt_tokens: blocks * 64,
                run,
                cold_ttft: cold,
                warm_ttft: warm,
            };
            each(&p);
            out.push(p);
        }
    }
    Ok(out)
}

async fn ttft(
    http: &reqwest::Client,
    url: &str,
    body: &serde_json::Value,
    timeout: Duration,
) -> Result<Duration> {
    let sent = Instant::now();
    let (res, first) = stream(http, url, body, timeout, sent).await;
    if let Err(e) = res {
        bail!("calibration request failed: {}", failure(&e, timeout));
    }
    Ok(first.unwrap_or_else(|| sent.elapsed()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_speed_subtracts_the_fixed_cost() {
        let p = Point {
            prompt_tokens: 10_000,
            run: 0,
            cold_ttft: Duration::from_millis(1_050),
            warm_ttft: Duration::from_millis(50),
        };
        assert_eq!(p.prefill_tokens_per_s().round(), 10_000.0);
        assert_eq!(csv_row(&p), "10000,0,1050.0,50.0,10000");
    }
}
