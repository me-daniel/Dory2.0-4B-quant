"""Sets M (chat) and MT (tool calls) of replies written by the BF16 reference, for KL on model-written tokens.

    python -I scripts/mset.py M-sel|M-test|MT-sel|MT-test|M-test2|MT-test2  -> data/SET.txt, .ids.npy, .spans.npy, results/mset-SET.md

Registered 22 Dec 2026, before any quant of ours exists. Replies are written at
2 loops, the count NVIDIA recommends as default. Each set is split by prompt into -sel (even picks, used to choose files)
and -test (odd picks, used only for claims). M is rendered with enable_thinking=True (the
model's default); MT with enable_thinking=False , so
the tool-call tokens fall inside the cap instead of after a long reasoning trace. Prompts are sent as token ids to llama-server's /completion; the reply comes back as token ids, so prompt + reply is
the exact stream the model saw and wrote. Temperature 0, seed 0, cap 2,048 tokens.
- M: open-perfectblend (mlabonne, rev af60f3c, shard train-00005-of-00006), 12 single-turn prompts per source,
  40-1,500 characters, seed 0.
- MT: Team-ACE/ToolACE (rev 6bda777, Apache-2.0), 48 records: first user turn plus the tool list from its system
  prompt, shuffled with seed 4.
A prompt sharing a 13-gram with calib, S or any TEST set, or holding a special token, is skipped. A sample whose ids do
not survive decode and re-encode with special-token parsing (what llama-perplexity --parse-special sees) is dropped.
-test2 (23 Dec): the next prompts in the same order, 6 per M source and 48 for MT, that also share no 13-gram with any earlier set.
spans.npy rows: [sample_start, reply_start, sample_end) in the concatenated stream. Frozen once written.
"""
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast  # AutoTokenizer refuses the unknown dory2 config

ROOT = Path(__file__).resolve().parent.parent
BIN, REF = ROOT / "vendor/llama.cpp/build/bin", ROOT / "models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
DL = ROOT / "scratch/dl"
CAP, NP, PORT, N = 2048, 8, 8097, 13
AVOID = ["calib.txt", "S.txt"] + [f"{d}-test.txt" for d in ("en-wiki", "code", "prose", "tool")]
PB = ("mlabonne/open-perfectblend", "af60f3c18201652a83a93f46fcfee1b646ba3df7", "data/train-00005-of-00006.parquet")
TA = ("Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734", "data.json")
HEAD = "Here is a list of functions in JSON format that you can invoke:"


def grams(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def perfectblend() -> list:
    import pyarrow.parquet as pq
    p = hf_hub_download(PB[0], PB[2], repo_type="dataset", revision=PB[1], local_dir=DL / "perfectblend")
    by: dict[str, list] = {}
    for r in pq.read_table(p).to_pylist():
        conv = r["conversations"]
        if conv[0]["from"] != "human" or sum(c["from"] == "human" for c in conv) != 1:
            continue
        q = conv[0]["value"].strip()
        if 40 <= len(q) <= 1500:
            by.setdefault(r["source"], []).append(([{"role": "user", "content": q}], None))
    rng, out = random.Random(0), []
    for src in sorted(by):
        rng.shuffle(by[src])
        out += [(src, x) for x in by[src]]
    return out  # filtered per source below, 12 each


def toolace() -> list:
    p = hf_hub_download(TA[0], TA[2], repo_type="dataset", revision=TA[1], local_dir=DL / "toolace")
    out = []
    for r in json.load(open(p)):
        s, conv = r["system"], r["conversations"]
        if HEAD not in s or not conv or conv[0]["from"] != "user":
            continue
        try:
            tools, _ = json.JSONDecoder().raw_decode(s[s.index(HEAD) + len(HEAD):].lstrip())
        except ValueError:
            continue
        if tools and 20 <= len(conv[0]["value"].strip()) <= 1500:
            out.append(("toolace", ([{"role": "user", "content": conv[0]["value"].strip()}],
                                    [{"type": "function", "function": t} for t in tools])))
    random.Random(4).shuffle(out)
    return out


def main() -> None:
    name = sys.argv[1] if sys.argv[1:] in (["M-sel"], ["M-test"], ["MT-sel"], ["MT-test"], ["M-test2"], ["MT-test2"]) else sys.exit(__doc__)
    base, part = name.split("-")
    txt = ROOT / f"data/{name}.txt"
    if txt.exists():
        sys.exit(f"{txt} exists; {name} is frozen once written")
    t = PreTrainedTokenizerFast.from_pretrained(ROOT / "models/tokenizer")
    special = set(t.all_special_tokens) | set(t.get_added_vocab())
    avoid = set().union(*(grams((ROOT / "data" / f).read_text(encoding="utf-8")) for f in AVOID))
    pool, per = (perfectblend(), 12) if base == "M" else (toolace(), 48)
    old, avoid2, new = per, set(), part == "test2"
    if new:
        per += 6 if base == "M" else 48
        avoid2 = set().union(*(grams(f.read_text(encoding="utf-8")) for f in (ROOT / "data").glob("*.txt")))
    picked, count, skipped = [], {}, 0
    for src, (msgs, tools) in pool:
        if count.get(src, 0) == per:
            continue
        j = json.dumps([msgs, tools], ensure_ascii=False)
        if any(s in j for s in special) or grams(j) & avoid:
            skipped += 1
            continue
        if count.get(src, 0) >= old and grams(j) & avoid2:
            skipped += 1
            continue
        try:
            s = t.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=base == "M")
        except Exception:  # noqa: BLE001  a schema the template refuses
            skipped += 1
            continue
        if not new or count.get(src, 0) >= old:
            picked.append((src, t.encode(s, add_special_tokens=False)))
        count[src] = count.get(src, 0) + 1
    if not new:
        picked = picked[0::2] if part == "sel" else picked[1::2]
    count = {}
    for src, _ in picked:
        count[src] = count.get(src, 0) + 1
    print(f"{name}: {len(picked)} prompts ({count}), {skipped} skipped", flush=True)

    url = f"http://127.0.0.1:{PORT}"
    srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(REF), "-ngl", "999", "--override-kv", "dory2.num_loops=int:2", "-c", str(NP * 4608), "-np", str(NP),
                            "--port", str(PORT), "--seed", "0"],
                           stdout=open(ROOT / f"logs/mset-{name}-server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=5)
                break
            except Exception:  # noqa: BLE001  503 while loading raises too
                time.sleep(2)
        else:
            sys.exit("server did not come up")

        def one(p):
            body = {"prompt": p[1], "n_predict": CAP, "temperature": 0.0, "seed": 0, "return_tokens": True,
                    "cache_prompt": False}
            req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=7200))

        with ThreadPoolExecutor(NP) as ex:
            replies = list(ex.map(one, picked))
    finally:
        srv.terminate()
        srv.wait()

    ids, spans, texts, dropped, cut, eos = [], [], [], 0, 0, 0
    for (src, p), r in zip(picked, replies):
        sample = p + r["tokens"]
        text = t.decode(sample, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if t.encode(text, add_special_tokens=False) != sample:  # llama-perplexity re-tokenizes the text
            dropped += 1
            continue
        spans.append((len(ids), len(ids) + len(p), len(ids) + len(sample)))
        ids += sample
        texts.append(text)
        cut += len(r["tokens"]) >= CAP
        eos += r.get("stop_type") == "eos" or bool(r.get("stopped_eos"))  # b12973 reports stop_type
    whole = "".join(texts)
    assert t.encode(whole, add_special_tokens=False) == ids, "concatenation does not round-trip"
    txt.write_text(whole, encoding="utf-8")
    np.save(ROOT / f"data/{name}.ids.npy", np.asarray(ids, np.int32))
    np.save(ROOT / f"data/{name}.spans.npy", np.asarray(spans, np.int64))
    reply = sum(e - b for _, b, e in spans)
    h = hashlib.sha256(txt.read_bytes()).hexdigest()
    (ROOT / f"results/mset-{name}.md").write_text(
        f"# Set {name}\n\nBuilt by `scripts/mset.py {name}` on {time.strftime('%Y-%m-%d %H:%M')}.\n\n"
        f"- Prompts {len(picked)} ({count}); skipped {skipped}; dropped for no round-trip {dropped}\n"
        f"- Tokens {len(ids):,} ({len(ids) // 2048} chunks of 2,048), reply tokens {reply:,}; replies at the cap {cut}, "
        f"ended by EOS {eos}\n- data/{name}.txt sha256 {h}\n", encoding="utf-8")
    print((ROOT / f"results/mset-{name}.md").read_text())


if __name__ == "__main__":
    main()
