"""Task benchmarks through llama-server, greedy, one file at a time: GSM8K, BFCL v3 simple, multiple and parallel, JSON schema.
2 loops unless --loops says otherwise; `compare` pairs two files item by item.

    python -I scripts/bench.py TASK NAME FILE.gguf [--n N] [--think on|off] [--np 8] [--loops K]
        -> results/bench/TASK-think{on,off}-NAME.jsonl (one line per item; reruns skip finished items)
    python -I scripts/bench.py compare CAND BASE     paired counts and exact McNemar p per task

Data (pinned, read as data only, scratch/dl/bench): openai/gsm8k rev 740312a (main test, 1,319 items), gorilla-llm/Berkeley-Function-Calling-Leaderboard rev 61fc060 (BFCL_v3_simple, 400 items, and
its possible answers), JSONSchemaBench Github_medium (60 valid schemas under 4,000 characters, numpy default_rng(4)
draw). --n takes the first N items. bfclm and bfclp are BFCL_v3_multiple (2-4 functions offered, one call expected) and BFCL_v3_parallel
(2-8 calls expected), 100 items each, drawn once with default_rng(23) and frozen in data/bfcl-pick.json (their ids under "multiple" and "parallel"; not included).
bfcl2, bfclm2 and bfclp2 are the items not in bfcl --n 200, bfclm and bfclp.
Settings: chat template via --jinja, thinking per request (chat_template_kwargs enable_thinking), temperature 0,
seed 0, max tokens 1,024 (gsm8k) or 512 (bfcl) with thinking off, 4,096 with it on.
Grading:
- gsm8k: the number after the last "Answer:", else the last number in the reply, equals the reference (as a float).
- json: the reply (code fences stripped) parses as one JSON value that validates under the schema (jsonschema).
- bfclp: as many calls as expected, and each expected call matched by a different one, in any order. bfclm as bfcl.
- bfcl: a simplified version of BFCL's AST check: exactly one tool call; its name is the expected function; every
  argument it passes is expected and its value is among the allowed values (numbers compared as floats, strings
  trimmed and case-folded, lists element-wise); every expected argument it omits allows "" (optional). Not the
  official checker; it does not cover BFCL's type coercions in full.
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "scratch/dl/bench"
BIN = Path(__import__("os").environ.get("BENCH_BIN", ROOT / "vendor/llama.cpp/build/bin"))
PORT = int(__import__("os").environ.get("BENCH_PORT", 8099))


def load(task):
    if task == "gsm8k":
        import pyarrow.parquet as pq
        rows = pq.read_table(D / "gsm8k/main/test-00000-of-00001.parquet").to_pylist()
        return [{"id": i, "q": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")}
                for i, r in enumerate(rows)]
    if task.startswith("bfcl"):
        B, k = D / "Berkeley-Function-Calling-Leaderboard", {"": "simple", "m": "multiple", "p": "parallel"}[task[4:].rstrip("2")]
        gt = {json.loads(x)["id"]: json.loads(x)["ground_truth"] for x in open(B / f"possible_answer/BFCL_v3_{k}.json")}
        rows = [json.loads(x) | {"gt": gt[json.loads(x)["id"]]} for x in open(B / f"BFCL_v3_{k}.json")]
        if k == "simple":
            return rows[200:] if task.endswith("2") else rows
        pick = set(json.load(open(ROOT / "data/bfcl-pick.json"))[k])
        return [x for x in rows if (x["id"] in pick) != task.endswith("2")]
    if task == "json":
        import jsonschema
        import numpy as np
        import pyarrow.parquet as pq
        js = []
        for r in pq.read_table(D / "battery/jsb_github_medium.parquet").to_pylist():
            if len(r["json_schema"]) >= 4000:
                continue
            try:
                sc = json.loads(r["json_schema"])
                jsonschema.validators.validator_for(sc).check_schema(sc)
            except Exception:  # noqa: BLE001  invalid schema: skipped
                continue
            js.append(r)
        pick = sorted(np.random.default_rng(4).choice(len(js), 60, replace=False).tolist())
        return [{"id": js[i]["unique_id"], "schema": js[i]["json_schema"]} for i in pick]
    if task == "ifeval":  # 200 prompts and Google's checker (scratch/dl/bench/gr, Apache-2.0)
        return [json.loads(x) | {"id": json.loads(x)["key"]} for x in open(D / "ifeval-200.jsonl")]
    sys.exit(f"unknown task {task}")


def schema(p):
    """BFCL's parameter types to JSON schema."""
    if isinstance(p, dict):
        p = {k: schema(v) for k, v in p.items()}
        t = p.get("type")
        if t in ("dict",):
            p["type"] = "object"
        elif t == "float":
            p["type"] = "number"
        elif t == "tuple":
            p["type"] = "array"
        elif t == "any":
            p.pop("type")
        return p
    if isinstance(p, list):
        return [schema(x) for x in p]
    return p


def request(task, item, think, maxtok):
    if task == "gsm8k":
        msgs = [{"role": "user", "content": item["q"] + "\n\nSolve it step by step, then give the final number on the "
                 "last line as 'Answer: <number>'."}]
        extra = {}
    elif task == "ifeval":
        msgs, extra = [{"role": "user", "content": item["prompt"]}], {}
    elif task == "json":
        msgs, extra = [{"role": "user", "content": "Reply with one JSON object that is valid under this JSON Schema, and "
                        "nothing else.\n\n" + item["schema"]}], {}
    else:
        msgs = item["question"][0]
        extra = {"tools": [{"type": "function", "function": {**f, "parameters": schema(f["parameters"])}}
                           for f in item["function"]]}
        if task.startswith("bfclp"):
            extra["parallel_tool_calls"] = True
    return {"messages": msgs, "temperature": 0, "seed": 0, "max_tokens": maxtok,
            "chat_template_kwargs": {"enable_thinking": think}, **extra}


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return float(s)
        except ValueError:
            return s
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def grade(task, item, msg):
    text = msg.get("content") or ""
    if task == "gsm8k":
        tail = text.rsplit("Answer:", 1)[-1] if "Answer:" in text else text
        nums = NUM.findall(tail)
        if not nums:
            return False
        try:
            return abs(float(nums[-1].replace(",", "").rstrip(".")) - float(item["gold"])) < 1e-6
        except ValueError:
            return False
    if task == "ifeval":  # strict: every instruction of the prompt followed
        sys.path[:0] = [str(D / "gr")] if str(D / "gr") not in sys.path else []
        import langdetect
        from instruction_following_eval import evaluation_lib as ife
        langdetect.DetectorFactory.seed = 0
        x = ife.InputExample(key=item["key"], instruction_id_list=item["instruction_id_list"], prompt=item["prompt"], kwargs=item["kwargs"])
        return ife.test_instruction_following_strict(x, {item["prompt"]: text}).follow_all_instructions
    if task == "json":
        import jsonschema
        t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
        try:
            jsonschema.validate(json.loads(t), json.loads(item["schema"]))
            return True
        except Exception:  # noqa: BLE001  unparsable or invalid
            return False
    calls, gt = msg.get("tool_calls") or [], item["gt"]
    if len(calls) != len(gt):
        return False
    fits = [[call_ok(c["function"], g) for g in gt] for c in calls]

    def match(c, free):  # every call gets its own expected call
        return c == len(calls) or any(fits[c][g] and match(c + 1, free - {g}) for g in free)
    return match(0, frozenset(range(len(gt))))


def call_ok(fn, want):
    (name, allowed), = want.items()
    if fn["name"] != name:
        return False
    try:
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    except json.JSONDecodeError:
        return False
    for k, v in args.items():
        if k not in allowed or norm(v) not in [norm(a) for a in allowed[k]]:
            return False
    return all(k in args or "" in vals for k, vals in allowed.items())


def compare(cand, base):
    """Per task: correct counts, items only one file got right, exact two-sided McNemar p, replies at the cap, missing calls."""
    import math
    for f in sorted((ROOT / "results/bench").glob(f"*-think*-{cand}.jsonl")):
        g = f.with_name(f.name.replace(f"-{cand}.jsonl", f"-{base}.jsonl"))
        if not g.exists():
            continue
        a, b = ({(r := json.loads(x))["id"]: r for x in open(p)} for p in (f, g))
        ids = [i for i in a if i in b]
        up, dn = (sum(x[i]["correct"] and not y[i]["correct"] for i in ids) for x, y in ((a, b), (b, a)))
        n, k = up + dn, min(up, dn)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
        cap = [sum(x[i]["finish"] == "length" for i in ids) for x in (a, b)]
        nocall = [sum(not x[i]["tool_calls"] for i in ids) for x in (a, b)] if f.name.startswith("bfcl") else ["-", "-"]
        print(f"{f.stem.rsplit('-' + cand, 1)[0]:<16} n {len(ids)}: {cand} {sum(a[i]['correct'] for i in ids)}, {base} "
              f"{sum(b[i]['correct'] for i in ids)}; only {cand} {up}, only {base} {dn}, p {p:.3f}; at the cap {cap}; no call {nocall}")


def main():
    if sys.argv[1:2] == ["compare"]:
        return compare(*sys.argv[2:4])
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("name")
    ap.add_argument("file")
    ap.add_argument("--n", type=int)
    ap.add_argument("--think", default="off")
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--loops", type=int, default=2, help="results of other counts than 2 are named NAME-kK")
    ap.add_argument("--last-loop", action="store_true", help="keep only the last loop's KV cache; results are named NAME-ll")
    ap.add_argument("--cap", type=int, help="other reply limit than the task's; results are named NAME-capN")
    ap.add_argument("--redo-cut", action="store_true", help="only the items NAME's own earlier run cut at its limit (needs --cap)")
    ap.add_argument("--start", type=int, default=0, help="first item, so --start 200 --n 400 runs items 200-399; results are named NAME-fromSTART")
    a = ap.parse_args()
    first = ROOT / f"results/bench/{a.task}-think{a.think}-{a.name}.jsonl"
    if a.cap:
        a.name += f"-cap{a.cap}"
    if a.start:
        a.name += f"-from{a.start}"
    if a.loops != 2:
        a.name += f"-k{a.loops}"
    kv = f"dory2.num_loops=int:{a.loops}"
    if a.last_loop:
        a.name += "-ll"
        kv += ",dory2.recurrent_kv_cache_mode=str:last_loop"
    think = a.think == "on"
    maxtok = 4096 if think else {"bfcl": 512, "bfcl2": 512, "ifeval": 2048}.get(a.task, 1024)
    maxtok = a.cap or maxtok
    items = load(a.task)[a.start : a.n]
    if a.redo_cut:
        assert a.cap, "--redo-cut needs --cap"
        cut = {r["id"] for r in map(json.loads, open(first)) if r["finish"] == "length"}
        items = [x for x in items if x["id"] in cut]
    out = ROOT / f"results/bench/{a.task}-think{a.think}-{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in open(out)} if out.exists() else set()
    todo = [x for x in items if x["id"] not in done]
    if not todo:
        print(f"{out.name}: all {len(items)} done")
        return
    ctx = a.np * (maxtok + 2048)
    log = open(ROOT / f"logs/bench-server-{a.name}.log", "w")
    srv = subprocess.Popen([str(BIN / "llama-server"), "-m", a.file, "-ngl", "99", "-c", str(ctx), "-np", str(a.np),
                            "--override-kv", kv, "--jinja", "--port", str(PORT), "--seed", "0"], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except Exception:  # noqa: BLE001  503 while loading
                time.sleep(1)
        else:
            sys.exit("server did not come up")
        t0, ntok = time.time(), 0

        def one(item):
            body = json.dumps(request(a.task, item, think, maxtok)).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                                         {"Content-Type": "application/json"})
            t1 = time.time()
            r = json.load(urllib.request.urlopen(req, timeout=3600))
            ch = r["choices"][0]
            return {"id": item["id"], "correct": ch.get("finish_reason") != "length" and grade(a.task, item, ch["message"]), "finish": ch.get("finish_reason"),
                    "tokens": r.get("usage", {}).get("completion_tokens", 0),
                    "seconds": round(time.time() - t1, 2), "content": ch["message"].get("content"),
                    "reasoning": ch["message"].get("reasoning_content"),
                    "tool_calls": ch["message"].get("tool_calls")}

        with open(out, "a") as f, ThreadPoolExecutor(a.np) as ex:
            for res in ex.map(one, todo):
                ntok += res["tokens"]
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
        dt = time.time() - t0
    finally:
        srv.terminate()
        srv.wait()
    rows = [json.loads(x) for x in open(out)]
    print(f"{out.name}: {sum(r['correct'] for r in rows)}/{len(rows)} correct; this run {len(todo)} items, "
          f"{ntok:,} tokens in {dt:.0f} s = {ntok / dt:.0f} tok/s, {sum(r['finish'] == 'length' for r in rows)} at the cap")


if __name__ == "__main__":
    main()
