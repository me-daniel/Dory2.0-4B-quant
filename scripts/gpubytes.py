"""Prints a GGUF's GPU-bytes proxy: file bytes minus token_embd's data. token_embd is an input-layer tensor that
llama.cpp keeps in a CPU buffer, never on the GPU (src/llama-arch.cpp, LLM_TENSOR_LAYER_INPUT), so this is the proxy
until the Metal buffer sizes are measured on load. Dory's head (output.weight) is untied and does run on the GPU.

    python -I scripts/gpubytes.py FILE.gguf [...]
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/llama.cpp/gguf-py"))
import gguf  # noqa: E402

for f in sys.argv[1:]:
    t = next(t for t in gguf.GGUFReader(f).tensors if t.name == "token_embd.weight")
    print(os.path.getsize(f) - int(t.n_bytes))
