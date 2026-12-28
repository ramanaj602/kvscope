#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""What vLLM counted during a run, from two scrapes of its /metrics page.

    vllm-metrics.py metrics-start.prom metrics-end.prom

Prints the run's prompt tokens and its prefix-cache hit tokens by the tier
that served them (vLLM's `prompt_tokens_cached_by_source`: device is the
GPU's own cache, host is CPU memory through an offload connector), from the
difference between the two scrapes. Counters are summed over their other
labels (model, engine). Uses only the standard library.
"""

import re
import sys

# name{labels} value, as in the Prometheus text format.
LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEnaNIf]+)')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')

WANTED = {
    "vllm:prompt_tokens": "prompt tokens",
    "vllm:prefix_cache_queries": "prefix-cache queries (tokens)",
    "vllm:prefix_cache_hits": "prefix-cache hits on the GPU (tokens)",
    "vllm:external_prefix_cache_hits": "hits from a KV connector (tokens)",
    "vllm:num_preemptions": "preemptions",
}
BY_SOURCE = "vllm:prompt_tokens_cached_by_source"


def read(path):
    """Counter totals: {(name, source or None): value}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            m = LINE.match(line.strip())
            if not m:
                continue
            name, labels, value = m.group(1), m.group(2) or "", m.group(3)
            if name.endswith("_total"):
                name = name[: -len("_total")]
            if name not in WANTED and name != BY_SOURCE:
                continue
            try:
                v = float(value)
            except ValueError:
                continue
            source = dict(LABEL.findall(labels)).get("source") if name == BY_SOURCE else None
            key = (name, source)
            out[key] = out.get(key, 0.0) + v
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    start, end = read(sys.argv[1]), read(sys.argv[2])
    delta = {k: end[k] - start.get(k, 0.0) for k in end}
    print("vLLM's own counts for this run:")
    for name, what in WANTED.items():
        if (name, None) in delta:
            print(f"  {what:<40} {delta[(name, None)]:>14,.0f}")
    sources = sorted(s for (n, s) in delta if n == BY_SOURCE)
    prompt = delta.get(("vllm:prompt_tokens", None))
    cached = 0.0
    for s in sources:
        v = delta[(BY_SOURCE, s)]
        cached += v
        share = f"  {100 * v / prompt:5.1f}% of prompt" if prompt else ""
        print(f"  {'cached tokens from ' + s:<40} {v:>14,.0f}{share}")
    if prompt and sources:
        computed = prompt - cached
        print(f"  {'computed (prompt minus cached)':<40} {computed:>14,.0f}  {100 * computed / prompt:5.1f}% of prompt")
    if not delta:
        print("  (no counters found; was vLLM's /metrics page reachable?)")


if __name__ == "__main__":
    main()
