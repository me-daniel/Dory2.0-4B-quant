#!/bin/sh
# Held-out scoring, once per final file. Every file is built, scored on SETS and deleted before the next one, so all of
# them share one reference per set and only one file is on disk. D1 comes from configs/D1.tt, stock-TYPE from llama-quantize.
# A finished row is skipped, so a stopped run can restart.
# usage: SETS="M-test ..." sh scripts/heldout.sh NAME...
set -eu
. "$(dirname "$0")/lib.sh"
for n in "$@"; do
    todo=""; for s in $SETS; do grep -q "^$n	" "$R/kl-$s-k2.tsv" 2>/dev/null || todo="$todo $s"; done
    [ -n "$todo" ] || { step "$n done already"; continue; }
    f="$M/$n.gguf"
    if [ ! -f "$f" ]; then
        case $n in
        stock-*) prio_wait; cpu_take; step "build $n"
            reserve 3 "$n" "$BIN/llama-quantize" --imatrix "$IMAT" "$REF" "$f.part" "${n#stock-}" > "$L/quantize-$n.log" 2>&1
            mv "$f.part" "$f"; cpu_give ;;
        *) sh "$ROOT/scripts/build.sh" "$n" "configs/$n.tt" ;;
        esac
    fi
    shasum -a 256 "$f" | awk -v n="$n" '{print n"\t"$1}' >> "$R/heldout-sha256.tsv"
    for s in $todo; do sh "$ROOT/scripts/score.sh" "$n" "$f" "$s"; done
    rm "$f"  # rebuilt from its recipe in about 25 s
done
