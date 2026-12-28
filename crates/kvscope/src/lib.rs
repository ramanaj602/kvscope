// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `kvscope` command: record vLLM KV-cache events, merge them with the
//! agent harness's events into one trace, and report why prompt tokens were
//! recomputed.
//!
//! ```text
//! kvscope listen-vllm --replica 0 --endpoint tcp://gpu-host:5557 --replay tcp://gpu-host:5558 --out engine-0.jsonl
//! kvscope merge --out run.jsonl engine-0.jsonl harness.jsonl
//! kvscope analyze run.jsonl --per-session
//! kvscope replay --traces cc-traces.jsonl --endpoint http://gpu-host:8000 --model Qwen/Qwen3-8B --out harness.jsonl
//! ```
#![forbid(unsafe_code)]

pub mod analyze;
pub mod calibrate;
pub mod engine;
pub mod listen;
pub mod merge;
pub mod replay;
pub mod simulate;
pub mod synth;
pub mod tracebench;
pub mod vllm;
