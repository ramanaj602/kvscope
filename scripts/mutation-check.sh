#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Mutation check: break mrmw-ring on purpose and require that a checker
# notices. A test suite that still passes on broken code proves nothing.
#
# Usage: scripts/mutation-check.sh <loom|miri> [--report]
#   loom   run tests/loom.rs against each mutant the Loom suite must catch
#   miri   run the Miri concurrent test (many weak-memory seeds) against each
#          ordering mutant
#   --report  print caught/missed for every mutant and always exit 0
#             (used to learn what a checker can see before gating on it)
set -euo pipefail
cd "$(dirname "$0")/.."
LIB=crates/mrmw-ring/src/lib.rs
mode=${1:?usage: mutation-check.sh <loom|miri> [--report]}
report=${2:-}

# name|perl substitution (applied with -0pi to $LIB)
ordering_mutants=(
  'no_release_fence|s/\n        fence\(Ordering::Release\);\n/\n/'
  'no_acquire_fence|s/\n            fence\(Ordering::Acquire\);\n/\n/'
  'relaxed_stable_tag|s/slot\.tag\.store\(pos \* 2, Ordering::Release\)/slot.tag.store(pos * 2, Ordering::Relaxed)/'
)
claim_mutants=(
  # The original design: "wait until not busy, then mark busy" (no CAS).
  'non_cas_claim|s/let swapped = slot\.tag\.compare_exchange_weak\(\s*current,\s*pos \* 2 \+ 1,\s*Ordering::Acquire,\s*Ordering::Relaxed,\s*\);\s*if swapped\.is_ok\(\) \{\s*break;[^\n]*\n\s*\}/slot.tag.store(pos * 2 + 1, Ordering::Relaxed);\n            break;/s'
  # Drop the "a newer position is already here" check.
  'no_lap_check|s/if current != EMPTY_TAG && \(current >> 1\) > pos \{/if false {/'
)

case $mode in
  loom)
    mutants=("${claim_mutants[@]}")
    check() { RUSTFLAGS="--cfg loom" cargo test -q -p mrmw-ring --no-default-features --release --test loom; }
    ;;
  miri)
    mutants=("${ordering_mutants[@]}")
    check() { MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-many-seeds=0..16" \
      cargo +nightly miri test -q -p mrmw-ring --no-default-features --lib concurrent; }
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac

restore() { git checkout -q -- "$LIB"; }
trap restore EXIT

# Baseline: the unmutated code must pass, or every "caught" below would be
# meaningless (a broken command fails for every mutant too).
if ! out=$(check 2>&1); then
  echo "ERROR: checker fails on the unmutated code:" >&2
  echo "$out" | tail -20 >&2
  exit 2
fi
echo "baseline passes"

missed=0
for m in "${mutants[@]}"; do
  name=${m%%|*}; sub=${m#*|}
  perl -0pi -e "$sub" "$LIB"
  if git diff --quiet -- "$LIB"; then echo "ERROR: mutant $name did not apply" >&2; exit 2; fi
  if out=$(check 2>&1); then
    echo "MISSED  $name"; missed=$((missed+1))
  else
    # Show the line that explains the failure (assertion, UB or race report).
    why=$(echo "$out" | grep -m1 -E "panicked|Undefined Behavior|data race|assertion|torn" || true)
    echo "caught  $name  -- ${why:-see full output}"
  fi
  restore
done
if [[ $report == --report ]]; then exit 0; fi
if (( missed > 0 )); then echo "$missed mutant(s) survived" >&2; exit 1; fi
echo "all ${#mutants[@]} mutants caught"
