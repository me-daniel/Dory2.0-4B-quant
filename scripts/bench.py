"""Task benchmarks for a GGUF through llama-server, with greedy decoding.

    python -I scripts/bench.py TASK NAME FILE.gguf [--n N] [--think on|off] [--np 8] [--loops K]
        Runs one file on one task. Writes results/bench/TASK-think{on,off}-NAME.jsonl,
        one line per item. A stopped run continues where it left off.
    python -I scripts/bench.py compare NAME_A NAME_B
        Compares two files on the items both have answered, with an exact McNemar test per task.

Tasks:
    gsm8k                  maths word problems (GSM8K, main test set)
    bfcl, bfclm, bfclp     tool calls (BFCL v3): one function offered, several offered, several calls
                           needed. bfclm and bfclp are fixed random picks of 100 items.
    bfcl2, bfclm2, bfclp2  the items left over: bfcl from item 200 on, and those outside the two picks
    json                   replies that must fit a JSON schema (JSONSchemaBench, Github_medium): 60
                           valid schemas under 4,000 characters, drawn with a fixed seed
    ifeval                 exact instructions (IFEval): 200 prompts, graded by Google's checker

Data is read from scratch/dl/bench and is not part of this repo:
    gsm8k/                                 openai/gsm8k, revision 740312a
    Berkeley-Function-Calling-Leaderboard/ gorilla-llm's dataset, revision 61fc060
    battery/jsb_github_medium.parquet      JSONSchemaBench, Github_medium
    ifeval-200.jsonl                       the 200 IFEval prompts
    gr/instruction_following_eval/         Google's IFEval checker (Apache-2.0)
The ids of the bfclm and bfclp picks are in data/bfcl-pick.json, also not included.

Grading:
    gsm8k   The number after the last "Answer:", or else the last number in the reply, is right.
    bfcl*   A simplified version of BFCL's own check, without all of its type conversions. The reply
            makes as many calls as expected, and each call matches a different expected one: same
            function, only expected arguments with allowed values, nothing required left out.
    json    The reply, without code fences, is valid JSON and fits the schema.
    ifeval  Strict: the reply follows every instruction in the prompt.
    A reply that was cut off at the token limit counts as wrong in every task.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "scratch/dl/bench"
RESULTS = ROOT / "results/bench"
BIN = Path(os.environ.get("BENCH_BIN", ROOT / "vendor/llama.cpp/build/bin"))
PORT = int(os.environ.get("BENCH_PORT", 8099))

BFCL_SUBSETS = {"bfcl": "simple", "bfclm": "multiple", "bfclp": "parallel"}
DEFAULT_LOOPS = 2
THINKING_LIMIT = 4096  # tokens per reply
NO_THINKING_LIMIT = {"bfcl": 512, "bfcl2": 512, "ifeval": 2048}  # other tasks: 1024
PROMPT_ROOM = 2048  # context tokens per slot on top of the reply limit

GSM8K_PROMPT = "\n\nSolve it step by step, then give the final number on the last line as 'Answer: <number>'."
JSON_PROMPT = "Reply with one JSON object that is valid under this JSON Schema, and nothing else.\n\n"
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


# Loading the tasks

def load(task):
    """All items of a task, each a dict with an "id"."""
    if task == "gsm8k":
        return load_gsm8k()
    if task.removesuffix("2") in BFCL_SUBSETS:
        return load_bfcl(BFCL_SUBSETS[task.removesuffix("2")], left_over=task.endswith("2"))
    if task == "json":
        return load_json_schemas()
    if task == "ifeval":
        return [item | {"id": item["key"]} for item in read_jsonl(DATA / "ifeval-200.jsonl")]
    sys.exit(f"unknown task {task}")


def load_gsm8k():
    import pyarrow.parquet as pq
    rows = pq.read_table(DATA / "gsm8k/main/test-00000-of-00001.parquet").to_pylist()
    return [{"id": i, "q": row["question"], "gold": row["answer"].split("####")[-1].strip().replace(",", "")}
            for i, row in enumerate(rows)]


def load_bfcl(subset, left_over):
    folder = DATA / "Berkeley-Function-Calling-Leaderboard"
    answers = {row["id"]: row["ground_truth"] for row in read_jsonl(folder / f"possible_answer/BFCL_v3_{subset}.json")}
    items = [item | {"gt": answers[item["id"]]} for item in read_jsonl(folder / f"BFCL_v3_{subset}.json")]
    if subset == "simple":
        return items[200:] if left_over else items
    picked = set(json.loads((ROOT / "data/bfcl-pick.json").read_text())[subset])
    if left_over:
        return [item for item in items if item["id"] not in picked]
    return [item for item in items if item["id"] in picked]


def load_json_schemas():
    import jsonschema
    import numpy as np
    import pyarrow.parquet as pq

    def usable(row):
        if len(row["json_schema"]) >= 4000:
            return False
        try:
            parsed = json.loads(row["json_schema"])
            jsonschema.validators.validator_for(parsed).check_schema(parsed)
        except Exception:  # noqa: BLE001  not a valid schema
            return False
        return True

    rows = [row for row in pq.read_table(DATA / "battery/jsb_github_medium.parquet").to_pylist() if usable(row)]
    picked = sorted(np.random.default_rng(4).choice(len(rows), 60, replace=False).tolist())
    return [{"id": rows[i]["unique_id"], "schema": rows[i]["json_schema"]} for i in picked]


# Asking the model

def schema(node):
    """Turns BFCL's parameter types into JSON schema types."""
    if isinstance(node, list):
        return [schema(child) for child in node]
    if not isinstance(node, dict):
        return node
    node = {key: schema(child) for key, child in node.items()}
    kind = node.get("type")
    if kind == "any":
        del node["type"]
    elif kind in ("dict", "float", "tuple"):
        node["type"] = {"dict": "object", "float": "number", "tuple": "array"}[kind]
    return node


def request(task, item, think, max_tokens):
    """The body of one chat request."""
    extra = {}
    if task == "gsm8k":
        messages = [{"role": "user", "content": item["q"] + GSM8K_PROMPT}]
    elif task == "ifeval":
        messages = [{"role": "user", "content": item["prompt"]}]
    elif task == "json":
        messages = [{"role": "user", "content": JSON_PROMPT + item["schema"]}]
    else:
        messages = item["question"][0]
        extra["tools"] = [{"type": "function", "function": {**function, "parameters": schema(function["parameters"])}}
                          for function in item["function"]]
        if task.startswith("bfclp"):
            extra["parallel_tool_calls"] = True
    return {"messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think}, **extra}


def ask(task, item, think, max_tokens):
    """Sends one item to the server and returns its result line."""
    body = json.dumps(request(task, item, think, max_tokens)).encode()
    http_request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                                          {"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(http_request, timeout=3600) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    message, finish = choice["message"], choice.get("finish_reason")
    return {"id": item["id"],
            "correct": finish != "length" and grade(task, item, message),
            "finish": finish,
            "tokens": reply.get("usage", {}).get("completion_tokens", 0),
            "seconds": round(time.time() - start, 2),
            "content": message.get("content"),
            "reasoning": message.get("reasoning_content"),
            "tool_calls": message.get("tool_calls")}


# Grading

def grade(task, item, message):
    """True if the reply solves the item."""
    text = message.get("content") or ""
    if task == "gsm8k":
        return grade_gsm8k(text, item["gold"])
    if task == "ifeval":
        return grade_ifeval(text, item)
    if task == "json":
        return grade_json(text, item["schema"])
    return grade_calls(message.get("tool_calls") or [], item["gt"])


def grade_gsm8k(text, gold):
    numbers = NUMBER.findall(text.rsplit("Answer:", 1)[-1])
    if not numbers:
        return False
    try:
        return abs(float(numbers[-1].replace(",", "").rstrip(".")) - float(gold)) < 1e-6
    except ValueError:
        return False


def grade_ifeval(text, item):
    checker = str(DATA / "gr")
    if checker not in sys.path:
        sys.path.insert(0, checker)
    import langdetect
    from instruction_following_eval import evaluation_lib
    langdetect.DetectorFactory.seed = 0  # its language guesses are random otherwise
    example = evaluation_lib.InputExample(key=item["key"], instruction_id_list=item["instruction_id_list"],
                                          prompt=item["prompt"], kwargs=item["kwargs"])
    result = evaluation_lib.test_instruction_following_strict(example, {item["prompt"]: text})
    return result.follow_all_instructions


def grade_json(text, schema_text):
    import jsonschema
    without_fences = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        jsonschema.validate(json.loads(without_fences), json.loads(schema_text))
    except Exception:  # noqa: BLE001  not JSON, or it doesn't fit the schema
        return False
    return True


def grade_calls(calls, expected):
    if len(calls) != len(expected):
        return False
    fits = [[call_fits(call["function"], wanted) for wanted in expected] for call in calls]

    def assign(i, free):
        """True if calls i, i+1, ... can each get an expected call of their own."""
        return i == len(calls) or any(fits[i][j] and assign(i + 1, free - {j}) for j in free)

    return assign(0, frozenset(range(len(expected))))


def call_fits(call, wanted):
    (name, allowed), = wanted.items()
    if call["name"] != name:
        return False
    try:
        arguments = json.loads(call["arguments"]) if isinstance(call["arguments"], str) else call["arguments"]
    except json.JSONDecodeError:
        return False
    for key, value in arguments.items():
        if key not in allowed or normalize(value) not in [normalize(option) for option in allowed[key]]:
            return False
    return all(key in arguments or "" in options for key, options in allowed.items())  # "" marks an optional one


def normalize(value):
    """Numbers, also as text, become floats. Other text is trimmed and lower-cased."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        try:
            return float(text)
        except ValueError:
            return text
    if isinstance(value, (list, tuple)):
        return [normalize(entry) for entry in value]
    if isinstance(value, dict):
        return {key: normalize(entry) for key, entry in value.items()}
    return value


# Comparing two files

def mcnemar(wins, losses):
    """Exact two-sided p-value for items that only one of two files got right."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def compare(name_a, name_b):
    for path_a in sorted(RESULTS.glob(f"*-think*-{name_a}.jsonl")):
        path_b = path_a.with_name(path_a.name.replace(f"-{name_a}.jsonl", f"-{name_b}.jsonl"))
        if not path_b.exists():
            continue
        a, b = ({row["id"]: row for row in read_jsonl(path)} for path in (path_a, path_b))
        pairs = [(a[i], b[i]) for i in a if i in b]
        only_a = sum(x["correct"] and not y["correct"] for x, y in pairs)
        only_b = sum(y["correct"] and not x["correct"] for x, y in pairs)
        cut = [sum(pair[side]["finish"] == "length" for pair in pairs) for side in (0, 1)]
        no_call = ["-", "-"]
        if path_a.name.startswith("bfcl"):
            no_call = [sum(not pair[side]["tool_calls"] for pair in pairs) for side in (0, 1)]
        task = path_a.stem.rsplit("-" + name_a, 1)[0]
        print(f"{task:<16} n {len(pairs)}: {name_a} {sum(x['correct'] for x, _ in pairs)}, "
              f"{name_b} {sum(y['correct'] for _, y in pairs)}; "
              f"only {name_a} {only_a}, only {name_b} {only_b}, p {mcnemar(only_a, only_b):.3f}; "
              f"at the cap {cut}; no call {no_call}")


# Running one file

def wait_for_server():
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return
        except Exception:  # noqa: BLE001  not up yet, or 503 while the model loads
            time.sleep(1)
    sys.exit("server did not come up")


def parse_args():
    parser = argparse.ArgumentParser(description="Runs one GGUF on one task.")
    parser.add_argument("task")
    parser.add_argument("name", help="name of the file in the results")
    parser.add_argument("file")
    parser.add_argument("--n", type=int, help="stop after item N")
    parser.add_argument("--start", type=int, default=0,
                        help="skip the first START items; results are named NAME-fromSTART")
    parser.add_argument("--think", choices=["on", "off"], default="off")
    parser.add_argument("--np", type=int, default=8, help="requests at the same time")
    parser.add_argument("--loops", type=int, default=DEFAULT_LOOPS,
                        help="how often the model runs its looped layers; other counts than 2 are named NAME-kK")
    parser.add_argument("--cap", type=int, help="another token limit per reply; results are named NAME-capN")
    parser.add_argument("--redo-cut", action="store_true",
                        help="only the items that NAME's run with the normal limit cut off (needs --cap)")
    args = parser.parse_args()
    if args.redo_cut and not args.cap:
        parser.error("--redo-cut needs --cap")
    return args


def main():
    if sys.argv[1:2] == ["compare"]:
        return compare(*sys.argv[2:4])
    args = parse_args()

    prefix = f"{args.task}-think{args.think}"
    name = args.name
    if args.cap:
        name += f"-cap{args.cap}"
    if args.start:
        name += f"-from{args.start}"
    if args.loops != DEFAULT_LOOPS:
        name += f"-k{args.loops}"
    out = RESULTS / f"{prefix}-{name}.jsonl"

    think = args.think == "on"
    max_tokens = args.cap or (THINKING_LIMIT if think else NO_THINKING_LIMIT.get(args.task, 1024))
    items = load(args.task)[args.start:args.n]
    if args.redo_cut:
        cut = {row["id"] for row in read_jsonl(RESULTS / f"{prefix}-{args.name}.jsonl") if row["finish"] == "length"}
        items = [item for item in items if item["id"] in cut]
    done = {row["id"] for row in read_jsonl(out)} if out.exists() else set()
    todo = [item for item in items if item["id"] not in done]
    if not todo:
        print(f"{out.name}: all {len(items)} done")
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    command = [str(BIN / "llama-server"), "-m", args.file, "-ngl", "99",
               "-c", str(args.np * (max_tokens + PROMPT_ROOM)), "-np", str(args.np),
               "--override-kv", f"dory2.num_loops=int:{args.loops}", "--jinja", "--port", str(PORT), "--seed", "0"]
    tokens = 0
    with open(ROOT / f"logs/bench-server-{name}.log", "w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for_server()
            start = time.time()
            with open(out, "a") as f, ThreadPoolExecutor(args.np) as pool:
                for row in pool.map(lambda item: ask(args.task, item, think, max_tokens), todo):
                    tokens += row["tokens"]
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            seconds = time.time() - start
        finally:
            server.terminate()
            server.wait()

    rows = read_jsonl(out)
    print(f"{out.name}: {sum(row['correct'] for row in rows)}/{len(rows)} correct; this run {len(todo)} items, "
          f"{tokens:,} tokens in {seconds:.0f} s = {tokens / seconds:.0f} tok/s, "
          f"{sum(row['finish'] == 'length' for row in rows)} at the cap")


if __name__ == "__main__":
    main()
