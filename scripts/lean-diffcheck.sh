#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Differential test: the Rust classifier and the compiled Lean model must
# produce identical reports on random traces.
#
# Usage: scripts/lean-diffcheck.sh [count] [seed]
# Needs `lake` (elan) on PATH; CI installs it.
set -euo pipefail
cd "$(dirname "$0")/.."
count=${1:-1000}
seed=${2:-20261219}

cargo build -q --release -p kvscope-core --example lean_diff
(cd proofs && lake build kvscope-lean)
rust=target/release/examples/lean_diff
lean=proofs/.lake/build/bin/kvscope-lean

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
"$rust" gen "$dir" "$count" "$seed"

requests=0
for f in "$dir"/*.jsonl; do
  "$rust" classify "$f" > "$dir/rust.out"
  "$lean" < "$f" > "$dir/lean.out"
  if ! cmp -s "$dir/rust.out" "$dir/lean.out"; then
    echo "MISMATCH on $(basename "$f"):" >&2
    diff "$dir/rust.out" "$dir/lean.out" | head -20 >&2
    echo "--- trace ---" >&2
    cat "$f" >&2
    exit 1
  fi
  requests=$((requests + $(wc -l < "$dir/rust.out")))
done
echo "Rust and Lean agree on $count traces ($requests requests)"
