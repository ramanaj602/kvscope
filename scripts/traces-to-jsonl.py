#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write cc-traces in the one-trace-per-line JSON layout `kvscope replay` reads.

Hugging Face datasets come as JSON Lines, JSON or Parquet. This accepts any
of them (files or directories, searched recursively) and writes one JSON
trace per line. In Parquet, nested fields that a row doesn't have come back
as nulls, and a `requests` column may be a JSON string; both are undone so
each trace looks as it did in JSON.

    traces-to-jsonl.py /workspace/traces -o /workspace/traces.jsonl
"""

import argparse
import json
import math
import pathlib
import sys


def clean(v):
    """Drop nulls (Parquet's padding for absent fields) and NaNs, recursively."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items() if x is not None and not _nan(x)}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if hasattr(v, "tolist"):  # numpy arrays and scalars
        return clean(v.tolist())
    return v


def _nan(x):
    return isinstance(x, float) and math.isnan(x)


def normalize(trace):
    trace = clean(trace)
    reqs = trace.get("requests")
    if isinstance(reqs, str):
        trace["requests"] = reqs = json.loads(reqs)
    if not isinstance(trace.get("id"), str) or not isinstance(reqs, list):
        raise ValueError("not a trace: needs a string 'id' and a 'requests' list")
    trace["requests"] = [clean(r) for r in reqs]
    return trace


def rows(path):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq  # only needed for Parquet

        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    elif suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif suffix == ".json":
        with path.open() as f:
            data = json.load(f)
        yield from data if isinstance(data, list) else [data]


def inputs(paths):
    for p in map(pathlib.Path, paths):
        if p.is_dir():
            yield from sorted(
                q for q in p.rglob("*")
                if q.suffix.lower() in {".parquet", ".jsonl", ".json"}
                # Skip hidden files and folders, such as Hugging Face's .cache.
                and not any(part.startswith(".") for part in q.relative_to(p).parts)
            )
        else:
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", help="files or directories")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    n = skipped = 0
    with open(args.out, "w") as out:
        for path in inputs(args.inputs):
            for i, row in enumerate(rows(path)):
                try:
                    t = normalize(row)
                except ValueError as e:
                    skipped += 1
                    if skipped <= 3:
                        print(f"{path} row {i}: skipped: {e}", file=sys.stderr)
                    continue
                out.write(json.dumps(t, separators=(",", ":")) + "\n")
                n += 1
    print(f"wrote {n} traces to {args.out} ({skipped} rows skipped)", file=sys.stderr)
    if n == 0:
        sys.exit("no traces found")


if __name__ == "__main__":
    main()
