#!/bin/sh
# GPU memory and speed of a GGUF from llama.cpp's own log: Metal model, KV, recurrent-state and compute buffers at 8K and 32K
# context (f16 KV, ub 512, per-loop KV cache), then prompt and generation speed at 1, 2 and 4 loops (about 1,000 prompt
# tokens, 256 new ones).
# usage: sh scripts/footprint.sh NAME FILE.gguf   -> results/footprint-NAME.txt
set -eu
. "$(dirname "$0")/lib.sh"
trap 'gpu_done' EXIT
name=$1 f=$2 out="$R/footprint-$name.txt"
gpu_wait
run() { "$BIN/llama-completion" -m "$f" -ub 512 -ngl 999 -ctk f16 -ctv f16 -no-cnv --temp 0 --no-escape "$@" > /dev/null 2> "$log" < /dev/null; }
{
    echo "# $(basename "$f"): $(stat -f %z "$f") bytes; $(sysctl -n machdep.cpu.brand_string), $(date '+%d %b %Y'), fork $(git -C "$ROOT/vendor/llama.cpp" rev-parse --short HEAD)"
    for k in 1 2 4; do for c in 8192 32768; do
        log="$L/footprint-$name-k$k-c$c.log"
        run -c $c -n 1 -p "Hello" -v --override-kv "dory2.num_loops=int:$k" || { echo "k=$k c=$c FAILED"; continue; }
        # last line per buffer kind, since the log can hold a fit-probe context first; but the model is summed: Metal maps it in
        # several buffers, and the probe reports 0 for it
        LC_ALL=C awk -v k=$k -v c=$c '/buffer size/ { for (i=1;i<NF;i++) if ($(i+1)=="MiB") v=$i
              if (/CPU/) next
              if (/model buffer/) m+=v; else if (/KV buffer/) kv=v; else if (/RS buffer/) rs=v; else if (/compute buffer/) cb=v }
            END { printf "loops %s, context %s: GPU %.2f GB = model %.0f + KV %.0f + state %.0f + compute %.0f MiB\n", k, c, (m+kv+rs+cb)*1.048576/1000, m, kv, rs, cb }' "$log"
    done; done
    head -c 4500 "$ROOT/data/prose-test.txt" > "$L/speed-prompt.txt"
    for k in 1 2 4; do
        log="$L/speed-$name-k$k.log"
        run -c 8192 -n 256 --ignore-eos -f "$L/speed-prompt.txt" --override-kv "dory2.num_loops=int:$k" || { echo "speed k=$k FAILED"; continue; }
        LC_ALL=C awk -v k=$k '/eval time =/ { split($0,a,"/"); split(a[2],b," "); sub(/.*, */,"",a[2]); sub(/ tokens per second.*/,"",a[2])
              if (/prompt eval/) p=b[1]" prompt tokens at "a[2]; else e=b[1]" new tokens at "a[2] }
            END { print "loops " k ": " p " tok/s, " e " tok/s" }' "$log"
    done
} > "$out.part"
mv "$out.part" "$out"; cat "$out"
