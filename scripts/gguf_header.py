"""Tensor names, types and bytes of a GGUF, read from its header only: a local file, or a Hugging Face file by
HTTP range reads (no weights downloaded). Bytes come from shapes and ggml block sizes, so they are exact.

usage: python3 -I scripts/gguf_header.py FILE.gguf | <repo> <path-in-repo> [rev]  [--tensors] [--kv SUBSTR ...]
"""

import re
import struct
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/llama.cpp/gguf-py"))
import gguf  # noqa: E402  (the fork's gguf-py: it knows the fork's type ids)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
show_tensors = "--tensors" in sys.argv
want_kv = sys.argv[sys.argv.index("--kv") + 1:] if "--kv" in sys.argv else []
if want_kv:
    args = args[:len(args) - len(want_kv)]

if len(args) == 1:
    src = open(args[0], "rb")
    def fetch(start, n):
        src.seek(start)
        return src.read(n)
else:
    url = f"https://huggingface.co/{args[0]}/resolve/{args[2] if len(args) > 2 else 'main'}/{args[1]}"
    def fetch(start, n):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

buf, pos, CH = b"", 0, 4 << 20


def need(n):
    global buf
    while len(buf) < n:
        got = fetch(len(buf), CH)
        if not got:
            raise EOFError("header runs past the end of the file")
        buf += got


def rd(fmt):
    global pos
    n = struct.calcsize(fmt)
    need(pos + n)
    v = struct.unpack_from("<" + fmt, buf, pos)[0]
    pos += n
    return v


def rstr():
    global pos
    n = rd("Q")
    need(pos + n)
    s = buf[pos:pos + n].decode("utf-8", "replace")
    pos += n
    return s


SCAL = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rval(t):
    if t == 8:
        return rstr()
    if t == 9:
        et, n = rd("I"), rd("Q")
        return [rval(et) for _ in range(n)]
    return rd(SCAL[t])


assert rd("I") == 0x46554747, "not a GGUF"
ver, n_t, n_kv = rd("I"), rd("Q"), rd("Q")
kv = {}
for _ in range(n_kv):
    k, t = rstr(), rd("I")
    kv[k] = rval(t)
arch = kv.get("general.architecture")
print(f"GGUF v{ver}, arch {arch}, {n_t} tensors, {n_kv} kv, general.file_type {kv.get('general.file_type')}")
for k, v in kv.items():
    if (want_kv and any(w in k for w in want_kv)) or (not want_kv and arch and k.startswith(f"{arch}.")):
        print(f"  {k} = {f'[{len(v)} items]' if isinstance(v, list) and len(v) > 32 else v}")

by_role, total, rows = defaultdict(lambda: [0, 0]), 0, []
for _ in range(n_t):
    name, nd = rstr(), rd("I")
    dims = [rd("Q") for _ in range(nd)]
    ty = gguf.GGMLQuantizationType(rd("I"))
    rd("Q")  # data offset
    block, size = gguf.GGML_QUANT_SIZES[ty]
    n = 1
    for d in dims:
        n *= d
    nbytes = n // block * size
    total += nbytes
    role = re.sub(r"^blk\.\d+\.", "", name)
    by_role[(role, ty.name)][0] += nbytes
    by_role[(role, ty.name)][1] += 1
    rows.append((name, ty.name, dims, nbytes))

print(f"tensor bytes {total:,} ({total / 1e9:.3f} GB)")
for (role, ty), (nb, cnt) in sorted(by_role.items(), key=lambda x: -x[1][0]):
    print(f"{nb / 1e9:8.3f} GB  {cnt:4d} x  {ty:8s} {role}")
if show_tensors:
    for name, ty, dims, nb in rows:
        print(f"  {name:48s} {ty:8s} {dims} {nb:,}")
