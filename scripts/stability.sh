#!/bin/sh
# Runs stability.py for one file at the given loop counts. usage: [SET=M-test] sh scripts/stability.sh NAME FILE.gguf LOOPS...
set -eu
. "$(dirname "$0")/lib.sh"
trap 'gpu_done' EXIT
name=$1 f=$2; shift 2; sfx=""; [ "${SET:-M-sel}" = M-sel ] || sfx="-$SET"
for k in "$@"; do
    [ -f "$R/stability/$name$sfx-k$k.json" ] && { step "$name k$k exists"; continue; }
    gpu_wait; "$PY" -I "$ROOT/scripts/stability.py" run "$name" "$f" "$k"; gpu_done
done
