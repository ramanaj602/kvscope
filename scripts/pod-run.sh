#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# One kvscope run on a GPU pod set up by pod-setup.sh: start a fresh vLLM
# with KV events on, record its events, replay agent traces against it, then
# merge and analyze at three user-wait cutoffs.
#
#   pod-run.sh calibrate                   # prefill speed and disk speed, ~15 min
#   pod-run.sh smoke                       # ~15 min end-to-end check
#   pod-run.sh run c12 --concurrency 12    # a real run, named c12
#   pod-run.sh run c12-x50 --concurrency 12 --pause-scale 0.02
#   TRACE_FORMAT=tracebench TRACES=/workspace/tracebench/data/window-018.json.gz \
#     pod-run.sh run tb18-c12 --concurrency 12
#
# Arguments after the name go to `kvscope replay` (see `kvscope replay --help`).
# Each run gets a fresh vLLM, so no cache carries over from the last one.
#
# Settings, as environment variables:
#   WORK            set up by pod-setup.sh                   (/workspace)
#   MODEL           model vLLM serves                        (Qwen/Qwen3-8B)
#   MAX_MODEL_LEN   vLLM --max-model-len                     (131072)
#   HF_OVERRIDES    vLLM --hf-overrides JSON; for Qwen3-8B past 40,960 tokens the
#                   default is YaRN rope scaling (see below); set to "" for none
#   GPU_MEM         vLLM --gpu-memory-utilization            (0.90)
#   TRACE_FORMAT    cc-traces or tracebench                  (cc-traces)
#   TRACES          cc-traces file, one trace per line, or a TraceBench window file
#                   ($WORK/traces.jsonl, or $WORK/tracebench/data/window-001.json.gz)
#   CUTOFFS         user-wait cutoffs to report, seconds     (30 60 120)
#   VLLM_ARGS       more arguments for `vllm serve`
#   OFFLOAD_GB      turn on vLLM's CPU offload with this many GB (10^9 bytes)
#                   of pinned host memory, to check `kvscope simulate`; the
#                   run then also records the tokens vLLM read back from CPU
#                   and the simulator's estimate for the same run
#   DISK_TEST_DIR   where `calibrate` tests the disk          ($WORK)
#                   On a network volume, point it at local disk (e.g. /root)
#
# Results go to $WORK/results/<name>/: the logs, merged traces, one report
# per cutoff (text and JSON), and what was run on what.

set -euo pipefail

WORK=${WORK:-/workspace}
MODEL=${MODEL:-Qwen/Qwen3-8B}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
GPU_MEM=${GPU_MEM:-0.90}
TRACE_FORMAT=${TRACE_FORMAT:-cc-traces}
case $TRACE_FORMAT in
  cc-traces) TRACES=${TRACES:-$WORK/traces.jsonl} ;;
  tracebench) TRACES=${TRACES:-$WORK/tracebench/data/window-001.json.gz} ;;
  *) echo "error: TRACE_FORMAT must be cc-traces or tracebench" >&2; exit 2 ;;
esac
read -r -a CUTOFFS <<<"${CUTOFFS:-30 60 120}"
read -r -a EXTRA_VLLM <<<"${VLLM_ARGS:-}"
OFFLOAD_GB=${OFFLOAD_GB:-}

# Qwen3-8B is trained for 40,960 positions. Past that, vLLM must stretch the
# model's rotary positions with YaRN, Qwen's documented method (factor 4 over
# 32,768 = 131,072), or long prompts run off its position table and the GPU
# aborts. vLLM 0.35 replaces the whole rope block with the override, so
# rope_theta (1,000,000 in the model's config) has to be repeated, and it
# takes the context limit from max_position_embeddings, not from YaRN's
# factor, so that is raised to match (YaRN sizes its own position table
# from original_max_position_embeddings x factor).
if [[ -z ${HF_OVERRIDES+set} ]]; then
  HF_OVERRIDES=""
  if [[ $MODEL == Qwen/Qwen3-8B && $MAX_MODEL_LEN -gt 40960 ]]; then
    if ((MAX_MODEL_LEN > 131072)); then
      echo "error: Qwen3-8B with YaRN factor 4 reaches 131072 tokens; lower MAX_MODEL_LEN" >&2
      exit 2
    fi
    HF_OVERRIDES='{"max_position_embeddings":131072,"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
  fi
fi
override_args=()
[[ -n $HF_OVERRIDES ]] && override_args=(--hf-overrides "$HF_OVERRIDES")

# vLLM's own CPU offload (the OffloadingConnector), at the GPU's block size,
# so that what it can read back lines up with what `kvscope simulate`
# models. It writes prompt blocks to CPU as they are made and evicts LRU.
offload_args=()
if [[ -n $OFFLOAD_GB ]]; then
  [[ $OFFLOAD_GB =~ ^[0-9]+$ && $OFFLOAD_GB -gt 0 ]] ||
    { echo "error: OFFLOAD_GB must be a whole number of GB" >&2; exit 2; }
  offload_bytes=$((OFFLOAD_GB * 1000000000))
  # Pinned host memory has to fit in what the container may use, with room
  # for vLLM itself.
  avail=$(awk '/MemAvailable/ {print $2 * 1024}' /proc/meminfo)
  limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  [[ $limit =~ ^[0-9]+$ ]] && ((limit < avail)) && avail=$limit
  if ((offload_bytes > avail * 3 / 4)); then
    echo "error: OFFLOAD_GB=$OFFLOAD_GB is more than 3/4 of the $((avail / 1000000000)) GB this pod can use" >&2
    exit 2
  fi
  offload_args=(--kv-transfer-config "{\"kv_connector\": \"OffloadingConnector\", \"kv_role\": \"kv_both\",
    \"kv_connector_extra_config\": {\"cpu_bytes_to_use\": $offload_bytes}}")
fi

export RUSTUP_HOME="$WORK/.rustup" CARGO_HOME="$WORK/.cargo" HF_HOME="$WORK/.hf"
KVSCOPE="$WORK/kvscope/target/release/kvscope"
# shellcheck source=/dev/null
[[ -f "$WORK/venv/bin/activate" ]] && . "$WORK/venv/bin/activate"

HTTP_PORT=8000
EVENTS=tcp://127.0.0.1:5557
REPLAY=tcp://127.0.0.1:5558

usage() {
  sed -n '4,14p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

mode=${1:-}
case $mode in
  calibrate)
    name="calibrate-$(date +%Y%m%d-%H%M%S)"
    shift
    replay_args=("$@")
    ;;
  smoke)
    name="smoke-$(date +%Y%m%d-%H%M%S)"
    shift
    # Two sessions, pauses divided by 50, ten minutes at most: fast, and
    # not a measurement.
    replay_args=(--limit 2 --concurrency 2 --pause-scale 0.02 --duration 600 "$@")
    ;;
  run)
    [[ $# -ge 2 ]] || usage
    name=$2
    shift 2
    replay_args=("$@")
    ;;
  *) usage ;;
esac

[[ -x $KVSCOPE ]] || { echo "error: $KVSCOPE not built; run pod-setup.sh" >&2; exit 1; }
[[ -s $TRACES ]] || { echo "error: no traces at $TRACES" >&2; exit 1; }
command -v vllm >/dev/null || { echo "error: vllm not on PATH; run pod-setup.sh" >&2; exit 1; }

OUT="$WORK/results/$name"
if [[ -e $OUT ]]; then
  echo "error: $OUT exists; pick another name" >&2
  exit 1
fi
mkdir -p "$OUT"
log() { printf '[%s] %s\n' "$(date +%T)" "$*" | tee -a "$OUT/run.log"; }

pids=()
cleanup() {
  for p in "${pids[@]}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

if curl -sf "http://127.0.0.1:$HTTP_PORT/health" >/dev/null; then
  echo "error: something is already serving on port $HTTP_PORT; stop it first" >&2
  exit 1
fi

# What was run on what, for the write-up.
{
  echo "name: $name"
  echo "date: $(date -u +%FT%TZ)"
  echo "kvscope: $(git -C "$WORK/kvscope" describe --always --dirty) ($("$KVSCOPE" --version))"
  echo "vllm: $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)"
  echo "model: $MODEL"
  echo "max_model_len: $MAX_MODEL_LEN"
  echo "gpu_memory_utilization: $GPU_MEM"
  echo "traces: $TRACES ($TRACE_FORMAT)"
  echo "replay args: ${replay_args[*]}"
  echo "hf overrides: ${HF_OVERRIDES:-none}"
  echo "vllm args: ${EXTRA_VLLM[*]:-}"
  echo "cpu offload: ${OFFLOAD_GB:-none}${OFFLOAD_GB:+ GB}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null |
    sed 's/^/gpu: /' || true
} >"$OUT/meta.txt"

log "starting vLLM ($MODEL)"
# vLLM binds its event publisher only for a wildcard address (tcp://*:PORT);
# for a specific host it connects out instead, expecting the subscriber to
# bind, and the listener (which connects) would never meet it. The pod only
# exposes SSH, so binding all interfaces stays inside the pod.
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$HTTP_PORT" \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM" \
  --kv-events-config "{\"enable_kv_cache_events\": true, \"publisher\": \"zmq\",
    \"endpoint\": \"tcp://*:5557\", \"replay_endpoint\": \"tcp://127.0.0.1:5558\"}" \
  "${override_args[@]}" "${offload_args[@]}" "${EXTRA_VLLM[@]}" >"$OUT/vllm.log" 2>&1 &
pids+=($!)

# Weights download on the first run, so allow a while.
for _ in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$HTTP_PORT/health" >/dev/null && break
  kill -0 "${pids[0]}" 2>/dev/null || { log "vLLM exited; see $OUT/vllm.log"; tail -20 "$OUT/vllm.log"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$HTTP_PORT/health" >/dev/null || { log "vLLM not up after 30 min"; exit 1; }
log "vLLM is up"

# The cache size decides how much gets evicted as much as the pauses do, so
# every run records it.
kv=$(grep -hoE "Available KV cache memory: [0-9.]+ GiB|GPU KV cache size: [0-9,]+ tokens" \
  "$OUT/vllm.log" | sort -u | paste -sd ';' - || true)
echo "kv cache: ${kv:-not reported by vLLM}" | tee -a "$OUT/meta.txt" | sed 's/^/  /'

# vLLM's counters before the replay; the same after it gives what this run
# did (prompt tokens, and hit tokens by the tier that served them).
curl -sf "http://127.0.0.1:$HTTP_PORT/metrics" >"$OUT/metrics-start.prom" || true

# Calibration: the GPU's prefill speed at several prompt lengths, measured
# one prompt at a time on the idle server, and the disk's speed, for the
# SSD-tier simulator. No replay, so no listener.
if [[ $mode == calibrate ]]; then
  log "measuring prefill speed (cold and warm, one prompt at a time)"
  "$KVSCOPE" calibrate --endpoint "http://127.0.0.1:$HTTP_PORT" --model "$MODEL" \
    --max-model-len "$MAX_MODEL_LEN" --out "$OUT/prefill.csv" "${replay_args[@]}" \
    2>&1 | tee "$OUT/calibrate.txt"
  kill -INT "${pids[0]}" 2>/dev/null || true

  # Disk: write then read a file on the volume, bypassing the page cache
  # where the filesystem allows it, so the read is the disk's, not memory's.
  mb=${DISK_TEST_MB:-4096}
  dir=${DISK_TEST_DIR:-$WORK}
  f="$dir/.kvscope-disk-test"
  fs=$(df -P "$dir" | awk 'NR==2 {print $1}')
  log "measuring the disk under $dir (${mb} MiB, filesystem $fs)"
  case $fs in
    *:*) log "note: $dir is network storage ($fs), not a local disk; for SSD speed use DISK_TEST_DIR=/root" ;;
  esac
  {
    w=$(dd if=/dev/zero of="$f" bs=1M count="$mb" oflag=direct conv=fsync 2>&1 ||
      dd if=/dev/zero of="$f" bs=1M count="$mb" conv=fsync 2>&1)
    echo "write: $(tail -n 1 <<<"$w")"
    if r=$(dd if="$f" of=/dev/null bs=1M iflag=direct 2>&1); then
      echo "read (direct): $(tail -n 1 <<<"$r")"
    else
      r=$(dd if="$f" of=/dev/null bs=1M 2>&1)
      echo "read (may be cached; direct I/O unsupported here): $(tail -n 1 <<<"$r")"
    fi
    echo "filesystem: $fs ($dir)"
  } | tee "$OUT/disk.txt"
  rm -f "$f"
  log "results in $OUT"
  exit 0
fi

# Started after vLLM is up; the replay endpoint fills in anything published
# before the listener connected.
log "starting the listener"
"$KVSCOPE" listen-vllm --replica 0 --endpoint "$EVENTS" --replay "$REPLAY" \
  --out "$OUT/engine-0.jsonl" 2>"$OUT/listen.log" &
listener=$!
pids+=("$listener")
sleep 2

log "replaying: ${replay_args[*]}"
"$KVSCOPE" replay --format "$TRACE_FORMAT" --traces "$TRACES" --endpoint "http://127.0.0.1:$HTTP_PORT" \
  --model "$MODEL" --max-model-len "$MAX_MODEL_LEN" --out "$OUT/harness.jsonl" \
  "${replay_args[@]}" >"$OUT/replay.txt" 2>&1 &
replay=$!
pids+=("$replay")
tail -n +1 -f --pid "$replay" "$OUT/replay.txt" &

# A replay without the listener measures nothing: stop at once if it goes.
while kill -0 "$replay" 2>/dev/null; do
  if ! kill -0 "$listener" 2>/dev/null; then
    kill -INT "$replay" 2>/dev/null || true
    log "PROBLEM: the listener stopped, so vLLM's KV events are not being recorded:"
    tail -5 "$OUT/listen.log" | tee -a "$OUT/run.log"
    exit 1
  fi
  sleep 2
done
wait "$replay" || { log "PROBLEM: the replay failed; see $OUT/replay.txt"; exit 1; }
sleep 1

# Let the last KV events arrive, then stop the listener so it writes its
# summary, and stop vLLM.
sleep 5
curl -sf "http://127.0.0.1:$HTTP_PORT/metrics" >"$OUT/metrics-end.prom" || true
kill -INT "$listener" 2>/dev/null || true
wait "$listener" 2>/dev/null || true
kill -INT "${pids[0]}" 2>/dev/null || true
log "listener: $(tail -1 "$OUT/listen.log")"

for cut in "${CUTOFFS[@]}"; do
  "$KVSCOPE" merge --user-wait-after "$cut" --out "$OUT/run-$cut.jsonl" \
    "$OUT/engine-0.jsonl" "$OUT/harness.jsonl" 2>"$OUT/merge-$cut.txt"
  "$KVSCOPE" analyze "$OUT/run-$cut.jsonl" >"$OUT/report-$cut.txt"
  "$KVSCOPE" analyze --json --per-session "$OUT/run-$cut.jsonl" >"$OUT/report-$cut.json"
done

first=${CUTOFFS[0]}
log "merge: $(cat "$OUT/merge-$first.txt")"
if grep -q "prompts: 0," "$OUT/merge-$first.txt"; then
  log "PROBLEM: no prompts in the harness log"
  exit 1
fi
if grep -q "matched_blocks: 0," "$OUT/merge-$first.txt"; then
  log "PROBLEM: no prompt block matched a block vLLM stored; the synthetic tokens"
  log "and vLLM's stored tokens differ (check vllm.log and the --token-range)"
  exit 1
fi

for cut in "${CUTOFFS[@]}"; do
  echo
  echo "=== user-wait cutoff ${cut}s ==="
  cat "$OUT/report-$cut.txt"
done | tee -a "$OUT/run.log"

# What vLLM itself counted: with CPU offload on, the tokens it read back
# from CPU (source "host"). kvscope sees a block read back from CPU as a
# new block on the GPU, like a recomputed one, so this is where the real
# saving shows.
if [[ -s $OUT/metrics-start.prom && -s $OUT/metrics-end.prom ]]; then
  python3 "$WORK/kvscope/scripts/vllm-metrics.py" "$OUT/metrics-start.prom" \
    "$OUT/metrics-end.prom" | tee "$OUT/vllm-counts.txt" | tee -a "$OUT/run.log"
fi

# With offload on, the simulator's estimate for this same run, with the same
# tier, to set beside vLLM's count.
if [[ -n $OFFLOAD_GB ]]; then
  prefill=$(find "$WORK/results" -maxdepth 2 -path '*calibrate-*' -name prefill.csv 2>/dev/null | sort | tail -1)
  prefill_args=()
  [[ -n $prefill ]] && prefill_args=(--prefill "$prefill")
  {
    echo
    echo "=== kvscope simulate, CPU tier of $OFFLOAD_GB GB, LRU, written on store as vLLM does ==="
    "$KVSCOPE" simulate "$OUT/run-$first.jsonl" --tier "cpu:$OFFLOAD_GB:25:25" --policy lru --write-through \
      "${prefill_args[@]}"
  } | tee "$OUT/simulate.txt" | tee -a "$OUT/run.log"
  "$KVSCOPE" simulate --json --write-through "$OUT/run-$first.jsonl" --tier "cpu:$OFFLOAD_GB:25:25" \
    --policy lru "${prefill_args[@]}" >"$OUT/simulate.json"
fi
log "results in $OUT"
