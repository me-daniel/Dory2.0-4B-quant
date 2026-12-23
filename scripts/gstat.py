"""Paired comparison of two KL runs on the same set: G = geometric mean over chunks of KL(cand) / KL(base).

    python -I scripts/gstat.py logs/kl-CAND-SET.log logs/kl-BASE-SET.log [...more CAND BASE pairs]

Reads the exact per-chunk means that our patched llama-perplexity prints ("chunk_kld N VALUE"). Prints G with a 95%
bootstrap interval over chunks (10,000 resamples, seed 0) and the number of chunks where the candidate is worse.
G < 1 favours the candidate. Both runs must cover the same chunks of the same set.
"""

import re
import sys

import numpy as np


def chunks(path: str) -> np.ndarray:
    v = [float(m.group(1)) for m in re.finditer(r"^chunk_kld \d+ (\S+)$", open(path, errors="replace").read(), re.M)]
    if not v:
        sys.exit(f"{path}: no chunk_kld lines (run with the patched llama-perplexity)")
    return np.array(v)


def g(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    if a.shape != b.shape:
        sys.exit(f"paired runs need the same chunks: {a.size} vs {b.size}")
    r = np.log(a / b)
    idx = np.random.default_rng(seed).integers(0, r.size, (n_boot, r.size))
    lo, hi = np.percentile(r[idx].mean(1), [2.5, 97.5])
    return float(np.exp(r.mean())), float(np.exp(lo)), float(np.exp(hi))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or len(args) % 2:
        sys.exit(__doc__)
    for cand, base in zip(args[::2], args[1::2]):
        a, b = chunks(cand), chunks(base)
        x, lo, hi = g(a, b)
        print(f"{cand} vs {base}: G {x:.4f} [{lo:.4f}, {hi:.4f}], mean KL {a.mean():.5f} vs {b.mean():.5f}, "
              f"worse in {int((a > b).sum())}/{a.size} chunks")
