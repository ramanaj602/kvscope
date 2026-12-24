#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Measure the pauses in a trace file the way `kvscope replay` will replay them.

Run this before any GPU run, to check the traces against published numbers
rather than trusting them. Gaps are measured per agent, as the replay does:

- main: a main-agent gap with no subagents in it (what --user-wait-after
  splits into tool calls and user waits), including what is left of a gap
  after its subagents finish
- task: time the main agent spends waiting on a group of subagents
- subagent: a gap between two requests of one subagent (a tool call)

    trace-gaps.py /workspace/traces.jsonl --plot /workspace/results/gaps.png
    trace-gaps.py /workspace/tracebench/data/window-*.json.gz

TraceBench window files (.json.gz) are read too. Every gap in them is a tool
call, so they are reported as one 'tool' line: labelled data for checking
what a user-wait cutoff does to real tool calls.
"""

import argparse
import gzip
import json
import sys


def stages(requests):
    """Main requests, and groups of consecutive subagents, as replay.rs does."""
    out = []
    for e in requests:
        if e.get("type") == "subagent":
            reqs = sorted(e.get("requests") or [], key=lambda r: r["t"])
            if not reqs:
                continue
            if out and out[-1][0] == "group":
                out[-1][1].append(reqs)
            else:
                out.append(("group", [reqs]))
        else:
            out.append(("main", e))
    return out


def end(r):
    return r["t"] + max(r.get("api_time") or 0.0, 0.0)


def stage_start(s):
    return s[1]["t"] if s[0] == "main" else min(g[0]["t"] for g in s[1])


def stage_end(s):
    return end(s[1]) if s[0] == "main" else max(end(r) for g in s[1] for r in g)


def gaps(trace):
    main, task, sub = [], [], []
    prev_end, had_main, group_started = None, False, None
    for s in stages(trace["requests"]):
        delay = 0.0 if prev_end is None else max(stage_start(s) - prev_end, 0.0)
        if s[0] == "group":
            if had_main and group_started is None:
                group_started = prev_end
            for reqs in s[1]:
                for a, b in zip(reqs, reqs[1:]):
                    sub.append(max(b["t"] - end(a), 0.0))
        else:
            if group_started is not None:
                task.append(max(prev_end - group_started, 0.0))
                group_started = None
            if had_main and delay > 0:
                main.append(delay)
            had_main = True
        prev_end = stage_end(s)
    return main, task, sub


def pct(v, q):
    v = sorted(v)
    if not v:
        return float("nan")
    i = min(max(int(-(-q * len(v) // 1)), 1), len(v)) - 1  # nearest rank
    return v[i]


def describe(name, v, cutoffs):
    if not v:
        return f"{name:<9} none"
    share = "  ".join(
        f">={c:g}s {sum(x >= c for x in v) / len(v):6.1%}" for c in cutoffs
    )
    return (
        f"{name:<9} n={len(v):<8} p50 {pct(v, .5):8.1f}s  p90 {pct(v, .9):8.1f}s  "
        f"p95 {pct(v, .95):8.1f}s  p99 {pct(v, .99):9.1f}s  max {max(v):9.1f}s  {share}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="+",
                    help="cc-traces (one JSON trace per line) or TraceBench window files")
    ap.add_argument("--cutoffs", default="30,60,120", help="seconds, comma-separated")
    ap.add_argument("--plot", help="write a histogram PNG here (needs matplotlib)")
    args = ap.parse_args()
    cutoffs = [float(c) for c in args.cutoffs.split(",")]

    main_g, task_g, sub_g, tool_g = [], [], [], []
    spans, n = [], 0
    for path in args.traces:
        if path.endswith(".json.gz"):
            # TraceBench: [nodes, episodes]; a turn is [gap_ms, in, out, node].
            with gzip.open(path, "rt") as f:
                _, episodes = json.load(f)
            for _, turns in episodes:
                g = [t[0] / 1000 for t in turns[1:]]
                tool_g += [x for x in g if x > 0]
                spans.append(sum(g))
                n += 1
            continue
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                t = json.loads(line)
                m, k, s = gaps(t)
                main_g += m
                task_g += k
                sub_g += s
                ends = [stage_end(x) for x in stages(t["requests"])]
                spans.append(max(ends, default=0.0))
                n += 1

    print(f"{n} sessions; session length p50 {pct(spans, .5) / 60:.1f} min, "
          f"p95 {pct(spans, .95) / 60:.1f} min, max {max(spans, default=0) / 3600:.1f} h")
    for name, v in [("main", main_g), ("task", task_g), ("subagent", sub_g)]:
        if v or not tool_g:
            print(describe(name, v, cutoffs))
    if tool_g:
        print(describe("tool", tool_g, cutoffs))
        print("(TraceBench: every gap is a tool call; the share above a cutoff is the")
        print(" share of real tool calls that cutoff would call user waits.)")
    print(
        "\nFor comparison (docs/classification.md#why-user_wait-exists): Microsoft's\n"
        "GitHub Copilot traces have gaps between model calls within a turn of\n"
        "p50 1.2 s and p95 37 s, and gaps between turns of p50 172 s and p95\n"
        "about 75 min. A 'main' distribution with no long tail at all would\n"
        "suggest the longest waits were filtered out of the dataset."
    )

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bins = np.logspace(-2, 5, 71)
        for name, v in [("main agent", main_g), ("subagent", sub_g),
                        ("waiting on subagents", task_g), ("TraceBench tool calls", tool_g)]:
            if v:
                ax.hist(np.clip(v, 1e-2, None), bins=bins, histtype="step", linewidth=1.5,
                        label=f"{name} (n={len(v)})")
        for c in cutoffs:
            ax.axvline(c, color="grey", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("gap, seconds (log scale)")
        ax.set_ylabel("gaps")
        ax.set_title("Pauses in the replayed traces; dotted lines: user-wait cutoffs")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"\nwrote {args.plot}", file=sys.stderr)


if __name__ == "__main__":
    main()
