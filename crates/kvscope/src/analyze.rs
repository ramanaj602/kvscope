// SPDX-License-Identifier: MIT OR Apache-2.0
//! `kvscope analyze`: classify a trace and summarize it.

use anyhow::{Context, Result};
use kvscope_core::{read_trace, Cause, Classifier, SessionId, Summary};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::BufRead;

#[derive(Debug, Default, Serialize)]
pub struct Analysis {
    pub total: Summary,
    pub by_session: BTreeMap<SessionId, Summary>,
}

pub fn analyze(input: impl BufRead) -> Result<Analysis> {
    let mut c = Classifier::new();
    let mut a = Analysis::default();
    for (i, e) in read_trace(input).enumerate() {
        let e = e?;
        if let Some(r) = c.observe(&e).with_context(|| format!("trace event {i}"))? {
            a.total.add(&r);
            a.by_session.entry(r.session).or_default().add(&r);
        }
    }
    Ok(a)
}

fn pct(n: u64, d: u64) -> String {
    if d == 0 {
        "-".into()
    } else {
        format!("{:.1}%", 100.0 * n as f64 / d as f64)
    }
}

/// A plain-text report.
pub fn render(a: &Analysis, per_session: bool) -> String {
    let mut s = String::new();
    let t = &a.total;
    let prompt = t.hit_tokens + t.computed_tokens();
    let computed = t.computed_tokens();
    let _ = writeln!(s, "requests        {:>12}", t.requests);
    let _ = writeln!(s, "prompt tokens   {:>12}", prompt);
    let _ = writeln!(
        s,
        "  cache hits    {:>12}  {:>6} of prompt",
        t.hit_tokens,
        pct(t.hit_tokens, prompt)
    );
    let _ = writeln!(
        s,
        "  computed      {:>12}  {:>6} of prompt",
        computed,
        pct(computed, prompt)
    );
    for c in Cause::ALL {
        let n = t.computed[c.index()];
        let _ = writeln!(
            s,
            "    {:<14}{:>10}  {:>6} of computed",
            c.name(),
            n,
            pct(n, computed)
        );
        if c == Cause::Cold {
            let _ = writeln!(
                s,
                "      {:<13}{:>9}  {:>6} of computed (partial last blocks; never cached)",
                "of which tail",
                t.tail_tokens,
                pct(t.tail_tokens, computed)
            );
        }
    }
    if per_session && !a.by_session.is_empty() {
        let _ = writeln!(
            s,
            "\nsession     requests    hit tokens  cold  wrong_replica  tool_pause  user_wait  capacity"
        );
        for (id, x) in &a.by_session {
            let _ = writeln!(
                s,
                "{:<10}{:>10}{:>14}{:>6}{:>15}{:>12}{:>11}{:>10}",
                id,
                x.requests,
                x.hit_tokens,
                x.computed[Cause::Cold.index()],
                x.computed[Cause::WrongReplica.index()],
                x.computed[Cause::ToolPause.index()],
                x.computed[Cause::UserWait.index()],
                x.computed[Cause::Capacity.index()]
            );
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_shows_every_cause() {
        let trace = r#"
{"kind":"block_stored","t_us":0,"replica":0,"blocks":[1]}
{"kind":"tool_start","t_us":1,"session":7}
{"kind":"block_removed","t_us":2,"replica":0,"blocks":[1]}
{"kind":"tool_end","t_us":3,"session":7}
{"kind":"request","t_us":4,"session":7,"replica":0,"blocks":[1,2],"block_size":16,"tail_tokens":4}
"#;
        let a = analyze(trace.as_bytes()).unwrap();
        assert_eq!(a.total.computed, [20, 0, 16, 0, 0]);
        let text = render(&a, true);
        assert!(text.contains("tool_pause"));
        assert_eq!(a.total.tail_tokens, 4);
        assert!(text.contains("of which tail"), "{text}");
        assert!(text.contains("44.4% of computed"), "{text}");
        assert!(text.contains("\n7 "));
    }

    #[test]
    fn invalid_trace_names_the_event() {
        let bad = "{\"kind\":\"tool_end\",\"t_us\":0,\"session\":1}\n";
        let err = analyze(bad.as_bytes()).unwrap_err();
        assert!(format!("{err:#}").contains("trace event 0"));
    }
}
