#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Dry-run pod-run.sh without a GPU: a fake vLLM (fake-vllm.py), small made-up
# traces, a smoke run and a real-time-style run with a small cache, then
# check the reports. CI runs this; it needs python3 with pyzmq, msgpack and
# pyarrow, and a release build of kvscope.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/bin" "$work/results"
ln -s "$repo" "$work/kvscope"
printf '#!/bin/sh\nexec python3 %s "$@"\n' "$repo/scripts/fake-vllm.py" >"$work/bin/vllm"
chmod +x "$work/bin/vllm"

# Six sessions: growing prompts, gaps from 0.4 s to 10 minutes, and a pair of
# subagents in each. Written as Parquet, to go through the converter.
python3 - "$work" <<'EOF'
import json, random, sys
import pyarrow as pa, pyarrow.parquet as pq
random.seed(1)
traces = []
for k in range(6):
    t, reqs, ids = 0.0, [], list(range(4))
    for i in range(8):
        ids = ids + [100 + i * 3 + j for j in range(random.randint(1, 3))]
        api = random.uniform(0.5, 3)
        reqs.append({"t": round(t, 3), "type": "n", "in": len(ids) * 64,
                     "out": random.randint(5, 40), "hash_ids": list(ids),
                     "api_time": round(api, 3)})
        t += api + random.choice([0.4, 2.0, 8.0, 45.0, 150.0, 600.0])
        if i == 3:
            for s in range(2):
                sub = [{"t": round(t + s * 0.5 + q * 4, 3), "type": "n", "in": 128 + q * 64,
                        "out": 5, "hash_ids": [0, 500 + s * 10] + [600 + s * 10 + r for r in range(q)],
                        "api_time": 1.0} for q in range(3)]
                reqs.append({"t": sub[0]["t"], "type": "subagent", "requests": sub})
            t += 14
    traces.append({"id": f"trace-{k}", "block_size": 64, "requests": reqs})
pq.write_table(pa.Table.from_pylist(traces), f"{sys.argv[1]}/traces.parquet")
EOF
python3 "$repo/scripts/traces-to-jsonl.py" "$work/traces.parquet" -o "$work/traces.jsonl"
python3 "$repo/scripts/trace-gaps.py" "$work/traces.jsonl" >"$work/gaps.txt"
grep -q "^main .*n=42" "$work/gaps.txt"

export PATH="$work/bin:$PATH" WORK="$work"

FAKE_VLLM_BLOCKS=200 "$repo/scripts/pod-run.sh" smoke >"$work/smoke.out" 2>&1 ||
  { cat "$work/smoke.out"; exit 1; }
grep -q "requests  *28 (0 failed)" "$work/smoke.out"

FAKE_VLLM_BLOCKS=60 "$repo/scripts/pod-run.sh" run c4 --concurrency 4 --pause-scale 0.01 \
  >"$work/c4.out" 2>&1 || { cat "$work/c4.out"; exit 1; }

# With a small cache, pauses cause evictions; the cutoffs move tokens between
# tool_pause and user_wait and change nothing else.
python3 - "$work/results/c4" <<'EOF'
import json, sys
reports = {}
for cut in (30, 60, 120):
    with open(f"{sys.argv[1]}/report-{cut}.json") as f:
        reports[cut] = json.load(f)["total"]
# computed is [cold, wrong_replica, tool_pause, user_wait, capacity]
base = reports[30]
assert base["computed"][2] + base["computed"][3] > 0, "no pause evictions"
for cut, r in reports.items():
    c, b = r["computed"], base["computed"]
    assert r["hit_tokens"] == base["hit_tokens"], cut
    assert (c[0], c[1], c[4]) == (b[0], b[1], b[4]), cut
    assert c[2] + c[3] == b[2] + b[3], cut
    print(f"cutoff {cut:>3}s: tool_pause {c[2]:>6}  user_wait {c[3]:>6}")
assert reports[30]["computed"][3] > reports[120]["computed"][3], "cutoff had no effect"
EOF
# A TraceBench window (made up, in its format): two episodes on a shared
# root. Every gap is a tool call, so no run of it has a user wait.
python3 - "$work" <<'EOF'
import gzip, json, sys
nodes = [[-1, 1024], [0, 512], [0, 256], [1, 512]]
episodes = [
    [0, [[0, 1064, 20, 0], [3000, 1546, 20, 1], [95000, 2078, 20, 3]]],
    [200, [[0, 1285, 20, 2], [70000, 1550, 20, 1]]],
]
with gzip.open(f"{sys.argv[1]}/window-001.json.gz", "wt") as f:
    json.dump([nodes, episodes], f)
EOF
TRACE_FORMAT=tracebench TRACES="$work/window-001.json.gz" FAKE_VLLM_BLOCKS=150 \
  "$repo/scripts/pod-run.sh" run tb --concurrency 2 --pause-scale 0.01 \
  >"$work/tb.out" 2>&1 || { cat "$work/tb.out"; exit 1; }
grep -q "pauses  *3 tool, 0 user wait" "$work/tb.out" || { cat "$work/tb.out"; exit 1; }
grep -q "prompt tokens  *7523 " "$work/tb.out" || { cat "$work/tb.out"; exit 1; }

# Calibration: prefill CSV and a disk test.
DISK_TEST_MB=16 "$repo/scripts/pod-run.sh" calibrate --lengths 1024,2048 --repeats 2 \
  >"$work/cal.out" 2>&1 || { cat "$work/cal.out"; exit 1; }
cal=$(ls -d "$work"/results/calibrate-*)
[[ $(wc -l <"$cal/prefill.csv") -eq 5 ]] || { cat "$cal/prefill.csv"; exit 1; }
grep -q "^write: .*copied" "$cal/disk.txt" || { cat "$cal/disk.txt"; exit 1; }
grep -q "^read" "$cal/disk.txt" || { cat "$cal/disk.txt"; exit 1; }

# The offload check: vLLM's counters before and after, and the simulator's
# estimate for the same run. The fake ignores the offload setting, so it
# reads nothing back from CPU; this checks the plumbing.
OFFLOAD_GB=1 FAKE_VLLM_BLOCKS=60 "$repo/scripts/pod-run.sh" run off --concurrency 4 \
  --pause-scale 0.01 >"$work/off.out" 2>&1 || { cat "$work/off.out"; exit 1; }
off="$work/results/off"
grep -q "cpu offload: 1 GB" "$off/meta.txt" || { cat "$off/meta.txt"; exit 1; }
grep -q "cached tokens from device" "$off/vllm-counts.txt" || { cat "$off/vllm-counts.txt"; exit 1; }
grep -q "^no tier: " "$off/simulate.txt" || { cat "$off/simulate.txt"; exit 1; }
grep -q "^cpu  *lru " "$off/simulate.txt" || { cat "$off/simulate.txt"; exit 1; }
# vLLM counted the same prompt tokens as the harness sent.
python3 - "$off" <<'EOF'
import json, re, sys
d = sys.argv[1]
counts = open(f"{d}/vllm-counts.txt").read()
prompt = int(re.search(r"prompt tokens\s+([\d,]+)", counts).group(1).replace(",", ""))
sim = json.load(open(f"{d}/simulate.json"))
assert prompt == sim["baseline"]["prompt_tokens"], (prompt, sim["baseline"]["prompt_tokens"])
print(f"offload check plumbing: {prompt} prompt tokens in both")
EOF

echo "pod scripts OK"
