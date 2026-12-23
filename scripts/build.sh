#!/bin/sh
# Builds one file from the BF16 reference with our imatrix: stock llama-quantize to base type Q8_0, every tensor named
# by the tensor-type file (first matching line wins) at its own type. Writes models/NAME.gguf and its header
# (results/headers/NAME.txt).
# Base type: llama-quantize ignores --tensor-type when the target type equals the source type (BF16),
# so the base is Q8_0. IMAT=... overrides the imatrix; SRC=... overrides the source GGUF (e.g. the vendor Q6_K, with
# --allow-requantize).
# usage: sh scripts/build.sh NAME configs/NAME.tt
set -eu
. "$(dirname "$0")/lib.sh"
trap 'cpu_give' EXIT
name=$1 tt=$2; f="$M/$name.gguf"
[ -f "$IMAT" ] || { echo "no imatrix: run scripts/imatrix.sh" >&2; exit 1; }
prio_wait; cpu_take; step "build $name ($tt)"
src=${SRC:-$REF}; rq=""; [ "$src" = "$REF" ] || rq="--allow-requantize"
reserve 3 "build-$name" "$BIN/llama-quantize" $rq --imatrix "$IMAT" --tensor-type-file "$ROOT/$tt" "$src" "$f.part" Q8_0 \
    > "$L/quantize-$name.log" 2>&1
mv "$f.part" "$f"; cpu_give
mkdir -p "$R/headers"; "$PY" -I "$ROOT/scripts/gguf_header.py" "$f" --tensors > "$R/headers/$name.txt"
step "$name: $(stat -f %z "$f") bytes, GPU $("$PY" -I "$ROOT/scripts/gpubytes.py" "$f")"
