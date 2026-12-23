"""Split per-token KL dumps into reply tokens (model-written) and the rest, for sets M and MT.

    [LOOPS=N] python -I scripts/kld_roles.py SET BASE_NAME CAND_NAME [...]   reads models/logits/kld-NAME-SET-kN.f32

llama-perplexity at -c 2048 scores positions 1,024-2,046 of each chunk; the KL at position p predicts token p+1, so it
takes the role of token p+1. Replies come from data/SET.spans.npy ([sample_start, reply_start, sample_end)). Per
chunk with reply tokens: the mean reply KL; G = geometric mean over those chunks of cand/base, 95% bootstrap over
chunks (10,000 resamples, seed 0).
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT, CTX, TAG = Path(__file__).resolve().parent.parent, 2048, "-k" + os.environ.get("LOOPS", "2")
first, n = CTX // 2, CTX - 1 - CTX // 2
name, names = sys.argv[1], sys.argv[2:]
if len(names) < 2:
    sys.exit(__doc__)
ids = np.load(ROOT / f"data/{name}.ids.npy")
reply = np.zeros(len(ids), bool)
for _, b, e in np.load(ROOT / f"data/{name}.spans.npy"):
    reply[b:e] = True
def dump(x):
    return np.fromfile(ROOT / f"models/logits/kld-{x}-{name}{TAG}.f32", np.float32)


K = [dump(x) for x in names]
nch = len(K[0]) // n
assert all(len(k) == nch * n for k in K), [len(k) for k in K]
# Dory's GGUF adds no BOS, so stream position p holds ids[p] and the KL at p predicts ids[p + 1].
role = np.stack([reply[c * CTX + first + 1: c * CTX + first + 1 + n] for c in range(nch)])
print(f"{name}{TAG}: {nch} chunks, reply share of scored tokens {role.mean():.3f}")
for lab, m in (("reply", role), ("other", ~role)):
    ok = m.sum(1) > 0
    means = [np.array([k.reshape(nch, n)[c][m[c]].mean() for c in range(nch) if ok[c]]) for k in K]
    for x, mu in zip(names[1:], means[1:]):
        r = np.log(mu / means[0])
        bs = np.exp(r[np.random.default_rng(0).integers(0, r.size, (10000, r.size))].mean(1))
        print(f"  {lab:5s} ({int(ok.sum())} chunks) {x} vs {names[0]}: KL {mu.mean():.5f} vs {means[0].mean():.5f}, "
              f"G {np.exp(r.mean()):.4f} [{np.quantile(bs, .025):.4f}, {np.quantile(bs, .975):.4f}]")
