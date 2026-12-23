#!/bin/sh
# Builds NVIDIA's Dory fork of llama.cpp (PR #32766, the revision NVIDIA's card pins) into vendor/llama.cpp/build with
# patches/*.diff applied, and writes results/env.md. 0001: per-chunk KL and
# --parse-special in llama-perplexity; 0003 stops llama-imatrix crashing on ops without inputs. JOBS (default 8) limits the compile; run it under nice.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
REV=c7a2009584dce855eb7dece379010e89f1ceb521
SRC="$ROOT/vendor/llama.cpp"
[ -d "$SRC/.git" ] || git clone -q --filter=blob:none --branch nemotron-academia https://github.com/shan18/llama.cpp.git "$SRC"
git -C "$SRC" checkout -q -f --detach "$REV"
for p in "$ROOT"/patches/*.diff; do git -C "$SRC" apply "$p"; done
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF >/dev/null
cmake --build "$SRC/build" --target llama-completion llama-server llama-perplexity llama-quantize llama-imatrix \
    llama-bench llama-tokenize -j "${JOBS:-8}" >/dev/null
{
    echo "# Build environment"; echo
    echo "Written by \`scripts/build-llama.sh\` on $(date -u '+%Y-%m-%d %H:%M UTC'). Do not edit by hand."; echo
    echo "- Engine: shan18/llama.cpp (branch nemotron-academia, PR #32766) at \`$REV\`, patches: $(cd "$ROOT/patches" && ls | tr '\n' ' ')"
    echo "- Build: Release, GGML_METAL=ON, $(cmake --version | head -1), $(cc --version | head -1)"
    echo "- Machine: $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion)"
} > "$ROOT/results/env.md"
echo "built $REV"
