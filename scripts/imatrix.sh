#!/bin/sh
# Imatrix on the BF16 reference from data/calib.txt (chat rendered in Dory's template, so --parse-special), 2,048-token
# chunks, --process-output so the head gets an entry. The loop-block tensors are visited LOOPS times per token and
# their entry pools every pass. LOOPS (default 2) as in score.sh; CHUNKS limits the text.
set -eu
. "$(dirname "$0")/lib.sh"
trap 'gpu_done' EXIT
k=${LOOPS:-2}; IMAT="$M/imatrix-calib-k$k.gguf"
[ -f "$IMAT" ] && { step "imatrix exists"; exit 0; }
gpu_wait; step "imatrix, $k loops"
"$BIN/llama-imatrix" -m "$REF" -f "$ROOT/data/calib.txt" --parse-special --no-escape --process-output -c 2048 -b 2048 -ub 2048 \
    -ngl 999 --override-kv "dory2.num_loops=int:$k" ${CHUNKS:+--chunks $CHUNKS} -o "$IMAT.part.gguf" > "$L/imatrix-k$k.log" 2>&1
mv "$IMAT.part.gguf" "$IMAT"; gpu_done; step "done $IMAT"
