"""Stability check: greedy replies to the M-sel prompts (or SET=M-test, results named NAME-M-test-kN), counting replies that loop or break off.

    python -I scripts/stability.py run NAME FILE.gguf LOOPS   -> results/stability/NAME-kLOOPS.json
    python -I scripts/stability.py compare BASE NAME LOOPS    paired counts; "unstable" = at least 3 more bad replies than BASE
    python -I scripts/stability.py from-msel                  BF16 at 2 loops, taken from M-sel
    python -I scripts/stability.py selftest

A reply is bad if it repeats (its tail is one block of 1-200 tokens repeated at least 4 times over at least 60 tokens) or if it
is empty after the thinking part. A reply that reaches the 2,048-token cap without repeating is counted apart as "capped": long
thinking is normal for this model, so compare prints it but it does not count as broken.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAP, NP, PORT = 2048, 8, 8098
SET = os.environ.get("SET", "M-sel")
SFX = "" if SET == "M-sel" else f"-{SET}"


def repeats(ids: list) -> bool:
    for p in range(1, 201):
        need = max(4 * p, 60)
        if len(ids) >= need + p and all(ids[-1 - i] == ids[-1 - i - p] for i in range(need - p)):
            return True
    return False


def run(name: str, gguf: str, k: str) -> None:
    import numpy as np
    ids, spans = np.load(ROOT / f"data/{SET}.ids.npy"), np.load(ROOT / f"data/{SET}.spans.npy")
    prompts = [ids[a:b].tolist() for a, b, _ in spans]
    url = f"http://127.0.0.1:{PORT}"
    srv = subprocess.Popen([str(ROOT / "vendor/llama.cpp/build/bin/llama-server"), "-m", gguf, "-ngl", "999", "-c", str(NP * 4608),
                            "-np", str(NP), "--port", str(PORT), "--seed", "0", "--override-kv", f"dory2.num_loops=int:{k}"],
                           stdout=open(ROOT / f"logs/stability-{name}{SFX}-k{k}.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(url + "/health", timeout=5)
                break
            except Exception:  # noqa: BLE001  503 while loading raises too
                time.sleep(2)
        else:
            sys.exit("server did not come up")

        def one(p):
            body = {"prompt": p, "n_predict": CAP, "temperature": 0.0, "seed": 0, "return_tokens": True, "cache_prompt": False}
            r = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(r, timeout=3600))
            return {"text": d["content"], "tokens": d["tokens"], "eos": d.get("stop_type") == "eos"}

        with ThreadPoolExecutor(NP) as ex:
            out = list(ex.map(one, prompts))
    finally:
        srv.terminate()
        srv.wait()
    save(name, k, out)


def save(name: str, k: str, out: list) -> None:
    for r in out:
        r["loop"] = repeats(r["tokens"])
        r["empty"] = r["eos"] and not r["text"].split("</think>")[-1].strip()
        r["capped"] = not r["eos"] and not r["loop"]
        r["n"] = len(r.pop("tokens"))
    d = ROOT / "results/stability"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}{SFX}-k{k}.json").write_text(json.dumps(out, indent=0))
    print(f"{name} k{k}: {len(out)} replies, loop {sum(r['loop'] for r in out)}, empty {sum(r['empty'] for r in out)}, "
          f"capped {sum(r['capped'] for r in out)}, mean tokens {sum(r['n'] for r in out) / len(out):.0f}")


def from_msel() -> None:
    """BF16's 2-loop replies are the ones M-sel is made of: same prompts, settings and server flags (mset.py)."""
    import numpy as np
    from transformers import PreTrainedTokenizerFast
    t = PreTrainedTokenizerFast.from_pretrained(ROOT / "models/tokenizer")
    ids, spans = np.load(ROOT / "data/M-sel.ids.npy"), np.load(ROOT / "data/M-sel.spans.npy")
    save("bf16", "2", [{"text": t.decode(ids[b:e], skip_special_tokens=False).removesuffix("<|im_end|>"), "tokens": ids[b:e].tolist(),
                        "eos": int(ids[e - 1]) == t.eos_token_id} for _, b, e in spans])


def compare(base: str, name: str, k: str) -> None:
    a, b = (json.loads((ROOT / f"results/stability/{x}{SFX}-k{k}.json").read_text()) for x in (base, name))
    assert len(a) == len(b), "different prompt counts"
    bad = [sum(r["loop"] or r["empty"] for r in x) for x in (a, b)]
    cap = [sum(r["capped"] for r in x) for x in (a, b)]
    new = [i for i, (x, y) in enumerate(zip(a, b)) if (y["loop"] or y["empty"]) and not (x["loop"] or x["empty"])]
    print(f"k{k}: bad {name} {bad[1]} vs {base} {bad[0]} of {len(a)}; capped {cap[1]} vs {cap[0]}; new bad prompts {new}; "
          f"{'UNSTABLE' if bad[1] - bad[0] >= 3 else 'stable'} by the registered rule")


if __name__ == "__main__":
    c = sys.argv[1:]
    if c[:1] == ["run"] and len(c) == 4:
        run(*c[1:])
    elif c[:1] == ["compare"] and len(c) == 4:
        compare(*c[1:])
    elif c == ["from-msel"]:
        from_msel()
    elif c == ["selftest"]:
        import random
        g = random.Random(0)
        x = [g.randrange(1000) for _ in range(500)]
        assert not repeats(x) and not repeats(x + [5] * 20) and repeats(x + [5] * 80)
        assert repeats(x + x[:50] * 5) and not repeats(x + x[:50] * 2) and repeats(x[:200] * 6) and not repeats([1, 2, 3])
        print("selftest ok")
    else:
        sys.exit(__doc__)
