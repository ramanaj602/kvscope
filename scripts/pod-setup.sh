#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Set up a rented GPU pod (RunPod or similar) for kvscope runs.
#
#   curl -sSfO https://raw.githubusercontent.com/ramanaj602/kvscope/main/scripts/pod-setup.sh
#   bash pod-setup.sh
#
# Everything goes under $WORK (default /workspace, RunPod's volume disk), so a
# stopped pod keeps it. Safe to run again: each step skips what is done.
#
# Settings, as environment variables:
#   WORK            where everything goes                    (/workspace)
#   KVSCOPE_REF     branch or tag to build                   (main)
#   VLLM_VERSION    vLLM release to install                  (0.35.0)
#   TRACES_REPO     Hugging Face dataset with the traces     (semianalysisai/cc-traces-weka-062126)
#   SKIP_TRACES=1   don't download traces
#   TRACEBENCH_REF  TraceBench release to fetch (a git tag or branch)   (main)
#
# Afterwards: scripts/pod-run.sh smoke, then real runs. See docs/running.md.

set -euo pipefail

WORK=${WORK:-/workspace}
KVSCOPE_REF=${KVSCOPE_REF:-main}
VLLM_VERSION=${VLLM_VERSION:-0.35.0}
TRACES_REPO=${TRACES_REPO:-semianalysisai/cc-traces-weka-062126}

export RUSTUP_HOME="$WORK/.rustup" CARGO_HOME="$WORK/.cargo"
export HF_HOME="$WORK/.hf" PIP_CACHE_DIR="$WORK/.pip-cache"
VENV="$WORK/venv"
REPO="$WORK/kvscope"

step() { printf '\n==> %s\n' "$*"; }

mkdir -p "$WORK" "$WORK/results"
cd "$WORK"

step "Checking the GPU"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "warning: nvidia-smi not found; vLLM needs an NVIDIA GPU" >&2
fi

step "System packages (tmux, git, build tools)"
missing=()
for tool in tmux git curl cc pkg-config; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if ((${#missing[@]})); then
  if command -v apt-get >/dev/null; then
    SUDO=""; [[ $(id -u) -eq 0 ]] || SUDO=sudo
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq tmux git curl build-essential pkg-config
  else
    echo "error: missing ${missing[*]} and no apt-get to install them" >&2
    exit 1
  fi
fi

step "Rust (in $CARGO_HOME, on the volume)"
if [[ ! -x "$CARGO_HOME/bin/cargo" ]]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
fi
# shellcheck source=/dev/null
. "$CARGO_HOME/env"
rustc --version

step "kvscope ($KVSCOPE_REF)"
if [[ ! -d "$REPO/.git" ]]; then
  git clone https://github.com/ramanaj602/kvscope "$REPO"
fi
git -C "$REPO" fetch -q origin
git -C "$REPO" checkout -q "$KVSCOPE_REF"
git -C "$REPO" pull -q --ff-only 2>/dev/null || true # a tag has nothing to pull
(cd "$REPO" && cargo build --release -p kvscope)
"$REPO/target/release/kvscope" --version

step "vLLM $VLLM_VERSION (in $VENV)"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck source=/dev/null
. "$VENV/bin/activate"
pip install -q --upgrade pip
if ! python -c "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
  pip install -q "vllm==$VLLM_VERSION"
fi
pip install -q huggingface_hub pyarrow matplotlib numpy
python -c "import vllm; print('vllm', vllm.__version__)"

if [[ ${SKIP_TRACES:-0} != 1 ]]; then
  step "Traces ($TRACES_REPO)"
  hf download "$TRACES_REPO" --repo-type dataset --local-dir "$WORK/traces-raw"
  if [[ ! -s "$WORK/traces.jsonl" ]]; then
    python "$REPO/scripts/traces-to-jsonl.py" "$WORK/traces-raw" -o "$WORK/traces.jsonl"
  fi

  step "Pause lengths in the traces (check these before any run counts)"
  python "$REPO/scripts/trace-gaps.py" "$WORK/traces.jsonl" \
    --plot "$WORK/results/gaps.png" | tee "$WORK/results/gaps.txt"

  step "TraceBench Agentic (Particle, Apache-2.0)"
  if [[ ! -d "$WORK/tracebench/.git" ]]; then
    git clone -q --depth 1 --branch "${TRACEBENCH_REF:-main}" \
      https://github.com/ParticleAI/tracebench "$WORK/tracebench"
  fi
  # Check the window files against the hashes in TraceBench's manifest
  # (our own check; TraceBench's code is not run).
  python - "$WORK/tracebench" <<'EOF'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
windows = json.loads((root / "manifest.json").read_text())["windows"]
bad = [w["window"] for w in windows
       if hashlib.sha256((root / f"data/window-{w['window']:03d}.json.gz").read_bytes()).hexdigest() != w["sha256"]]
if bad:
    sys.exit(f"TraceBench windows {bad} don't match the manifest")
print(f"{len(windows)} TraceBench windows match the manifest")
EOF
  python "$REPO/scripts/trace-gaps.py" "$WORK"/tracebench/data/window-*.json.gz \
    --plot "$WORK/results/gaps-tracebench.png" | tee "$WORK/results/gaps-tracebench.txt"
fi

step "Done"
cat <<EOF
Everything is under $WORK. In a new shell, first:

  export RUSTUP_HOME=$RUSTUP_HOME CARGO_HOME=$CARGO_HOME HF_HOME=$HF_HOME
  . $CARGO_HOME/env && . $VENV/bin/activate

Then check the whole chain end to end (about 15 minutes):

  tmux new -s kvscope
  $REPO/scripts/pod-run.sh smoke

Copy results to your laptop with the "SSH over exposed TCP" command, e.g.:

  rsync -av -e 'ssh -p <port>' root@<ip>:$WORK/results/ ./results/
EOF
