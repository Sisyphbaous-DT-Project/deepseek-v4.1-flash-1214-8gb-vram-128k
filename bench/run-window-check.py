"""Prefill width, append and native slot round trip with a shared fixed prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy

from run_retrieval import build_fixture

base = Path(__file__).resolve().parent
client = runpy.run_path(str(base / "run-multiturn-reuse.py"))
verify = runpy.run_path(str(base / "audit-p04.py"))
parser = argparse.ArgumentParser()
parser.add_argument("port", type=int)
parser.add_argument("out", type=Path)
parser.add_argument("--timeout", type=int)
parser.add_argument("--n-predict", type=int)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
size = int(os.getenv("P04_ROWS", "2048"))
saved = os.getenv("P04_SAVE") == "1"
data = {"rows": size, "cases": {}, "actions": {}}


def tokenize(text, bos=False):
    return client["post_json"](args.port, "/tokenize", {"content": text, "add_special": bos,
                                "parse_special": False}, args.timeout)["tokens"]


def snapshot():
    (args.out / "window.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def action(name):
    result = client["post_json"](args.port, "/slots/0?action=" + name, {"filename": "prefix.bin"}, args.timeout)
    data["actions"][name] = result
    snapshot()
    assert result["id_slot"] == 0
    return result


def run(label, tokens, warm, n):
    folder = args.out / label
    result = client["completion"](args.port, folder, tokens, warm, n, args.timeout)
    row = verify["read_case"](folder)
    print(label, len(tokens), result["cache_n"], result["tokens"], flush=True)
    assert result["tokens"] == row["tokens"]
    data["cases"][label] = result
    snapshot()
    assert result["cache_n"] == (size if warm else 0)
    return row


if os.getenv("P04_SHORT_PROBE") == "1":
    # 仅用于数值调试。抽取固定请求的末段，不计检索质量分。
    assert 0 < size < 8192 and not saved
    prompt, _ = build_fixture(tokenize, 2048 if size < 2048 else 8192, 1234)
    prompt, records = prompt[-size:], []
    data["short_probe"] = True
else:
    prompt, records = build_fixture(tokenize, size, 1234)
assert len(prompt) == size
data["records"] = records
run("root", prompt, False, 1 if saved else args.n_predict)
if saved:
    state = action("save")
    path = args.out.parent / "slots" / "prefix.bin"
    assert state["n_saved"] == size and state["n_written"] > 0 and path.is_file()
    with path.open("rb") as f:
        data["slot_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    more = prompt + tokenize("\nGive just the four codes in the specified order without explanations.\nValues:")
    hot = run("warm", more, True, args.n_predict)
    assert action("erase")["n_erased"] >= size
    state = action("restore")
    assert state["n_restored"] == size and state["n_read"] > 0
    restored = run("restored", more, True, args.n_predict)
    cold = run("cold", more, False, args.n_predict)
    data["restored_vs_warm"] = verify["compare"](restored, hot)
    data["warm_vs_cold"] = verify["compare"](hot, cold)
    snapshot()
    print(data["restored_vs_warm"], data["warm_vs_cold"], flush=True)
    if not data["restored_vs_warm"]["equal"] or data["restored_vs_warm"]["top_equal"] is False:
        raise SystemExit(3)
    if not data["warm_vs_cold"]["equal"]:
        raise SystemExit(4)
