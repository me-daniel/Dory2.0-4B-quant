# Shared paths and helpers, sourced by the run scripts.
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
BIN="$ROOT/vendor/llama.cpp/build/bin"; M="$ROOT/models"; L="$ROOT/logs"; R="$ROOT/results"
PY="$ROOT/.venv/bin/python"
mkdir -p "$L" "$R" "$M"
step() { echo "[$(date '+%H:%M:%S')] $*"; }
# Hooks for a shared machine (locks, disk space). They do nothing here; an optional scripts/local.sh can replace them.
gpu_wait() { :; }; gpu_done() { :; }; cpu_take() { :; }; cpu_give() { :; }; prio_wait() { :; }
reserve() { shift 2; "$@"; }  # reserve GB LABEL COMMAND...
REF="$M/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"   # NVIDIA's own BF16 GGUF: reference and quantize source
IMAT="${IMAT:-$M/imatrix-calib-k2.gguf}"
if [ -f "$ROOT/scripts/local.sh" ]; then . "$ROOT/scripts/local.sh"; fi
