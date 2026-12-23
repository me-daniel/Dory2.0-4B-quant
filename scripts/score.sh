#!/bin/sh
# KL of a GGUF against the BF16 reference on a frozen set, at LOOPS loops (default 2, NVIDIA's recommended count; the
# file's own default is 4). 2,048-token chunks as one batch and one ubatch, f16 KV on both sides, --no-escape. Chat sets
# (tool, M, MT) are tokenized with --parse-special (patch 0001) and their per-token KL is dumped for kld_roles.py.
# Reference logits cost about 0.26 MB per scored token (131,072 vocab, inferred). A reference is only valid at its own
# loop count, so the count is part of every file name.
# usage: [LOOPS=N] sh scripts/score.sh NAME FILE.gguf SET   -> logs/kl-NAME-SET-kN.log, a row in results/kl-SET-kN.tsv
set -eu
. "$(dirname "$0")/lib.sh"
trap 'gpu_done' EXIT
name=$1 f=$2 set=$3 k=${LOOPS:-2}; tag="$set-k$k"
txt="$ROOT/data/$set.txt"; ref="$M/logits/ref-$tag.kld"; out="$R/kl-$tag.tsv"
[ -f "$f" ] && [ -f "$txt" ] || { echo "missing $f or $txt" >&2; exit 1; }
mkdir -p "$M/logits"
case $set in tool*|M*) extra="--parse-special"; dump="$M/logits/kld-$name-$tag.f32"; rm -f "$dump" ;; *) extra=""; dump="" ;; esac
P="-c 2048 -b 2048 -ub 2048 -ngl 999 -ctk f16 -ctv f16 --no-escape --override-kv dory2.num_loops=int:$k $extra"
gpu_wait
if [ ! -f "$ref" ]; then
    step "reference logits $tag"
    gb=$(( $(stat -f %z "$txt") / 25000 + 1 ))  # over-estimate: 7.5 GB for M-sel's 219 kB, 1.6 GB for S's 47 kB
    # reserved only while it is written: afterwards the file itself lowers the free space
    # shellcheck disable=SC2086
    reserve "$gb" "ref-$tag" "$BIN/llama-perplexity" -m "$REF" -f "$txt" $P --kl-divergence-base "$ref.part" > "$L/ref-$tag.log" 2>&1
    mv "$ref.part" "$ref"
fi
step "KL $name on $tag"
# shellcheck disable=SC2086
env ${dump:+LLAMA_KLD_DUMP=$dump} "$BIN/llama-perplexity" -m "$f" -f "$txt" $P --kl-divergence-base "$ref" --kl-divergence \
    > "$L/kl-$name-$tag.log.part" 2>&1
mv "$L/kl-$name-$tag.log.part" "$L/kl-$name-$tag.log"
gpu_done
kl=$(grep -a -E '^Mean +KLD' "$L/kl-$name-$tag.log" | awk '{print $3}')
top=$(grep -a -E '^Same top p:' "$L/kl-$name-$tag.log" | awk '{print $4}')
[ -n "$kl" ] || { echo "no KL in logs/kl-$name-$tag.log: failed run, not a result" >&2; exit 1; }
[ -f "$out" ] || printf 'name\tbytes\tgpu_bytes\tmean_kl\tsame_top\n' > "$out"
printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$(stat -f %z "$f")" "$("$PY" -I "$ROOT/scripts/gpubytes.py" "$f")" "$kl" "$top" >> "$out"
[ "${DROP_REF:-0}" = 0 ] || rm "$ref"  # rebuilt when needed (15-28 s for S)
step "$name $tag: KL $kl, top $top"
