import argparse
import ast
import http.client
import os
import json
import re
import sys
from pathlib import Path
from time import monotonic

from real_cases import CASES, make_case, make_direct, score_case


def build_zh_dialogue(tokenize, size):
    del size
    text = (
        "System: 你是一个严谨、简洁的中文助手。\n"
        "User: 我明天从上海虹桥站乘坐 G7315 次列车去杭州出差，入住西湖边的湖滨酒店。\n"
        "Assistant: 好的，已记录：您明天乘 G7315 次列车从上海虹桥到杭州，入住湖滨酒店。\n"
        "User: 到杭州后，我应该先去哪里？\n"
        "Assistant: 您可以先去湖滨酒店办理入住，然后再去拜访客户。\n"
        "User: 我乘坐的是哪一趟列车？车次号是多少？\n"
        "Assistant: 您乘坐的是"
    )
    prompt = tokenize(text)
    records = dict(expected=["G7315"], question="车次号", prompt_text=text)
    return prompt, records, ""


def build_code(tokenize, size):
    del size
    text = (
        "请用 Python 实现函数 second_largest(nums)，返回列表中第二大的数（相同数值只计一次）。"
        "要求只输出一个 Python 代码块，不要解释。\n"
    )
    prompt = tokenize(text)
    records = dict(tests=[[[3, 1, 4, 4, 5], 4], [[10, 5, 8], 8], [[1, 2], 1], [[7, 7, 3, 2], 3]])
    return prompt, records, ""


def build_math(tokenize, size):
    del size
    text = (
        "应用题：某水果店购进15箱苹果，每箱26个。第一天卖出128个，第二天比第一天少卖35个。"
        "两天后还剩多少个苹果？请逐步推理，并在最后一行写「答案：数字」。\n"
    )
    prompt = tokenize(text)
    records = dict(answer=169, prompt_text=text)
    return prompt, records, ""


def build_longread(tokenize, size):
    header = "仓库管理规定汇编。以下每条记录一个仓库的库存上限与负责人代号。\n\n"
    clauses = []
    for i in range(400):
        clauses.append(
            "第%d条：仓库A%d的库存上限为%d件，负责人代号为K%d。\n" % (
                i + 1, i, 1000 + i * 7, 200 + (i * 13) % 97))
    base = tokenize(header + "".join(clauses))
    target = 7
    expected = 1000 + target * 7
    tail_text = "问题：根据上述规定，仓库A%d的库存上限是多少件？请直接回答数字。\n答：" % target
    tail = tokenize(tail_text)
    prompt = list(base)
    while len(prompt) + len(tail) < size:
        prompt.extend(tokenize("".join(clauses)))
    prompt.extend(tail)
    records = dict(target=target, expected=expected, prompt_text=header + clauses[0][:80] + "...")
    return prompt, records, ""


def grade_zh_dialogue(text, records):
    ok = all(k in text for k in records["expected"])
    return dict(task="zh-dialogue", correct=ok, expected=records["expected"], text=text,
                length_chars=len(text), unique_char_ratio=round(len(set(text)) / max(1, len(text)), 3))


def grade_code(text, records):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    syntax_ok = evaluated = False
    passed = 0
    error = ""
    try:
        ast.parse(code)
        syntax_ok = True
        from grade_function import evaluate
        result = evaluate(code, "second_largest", records["tests"])
        passed = result["passed"]
        error = result["error"]
        evaluated = result["evaluated"]
    except Exception as exc:  # noqa: BLE001
        error = type(exc).__name__ + ": " + str(exc)
    total = len(records["tests"])
    return dict(task="code", syntax_ok=syntax_ok, tests_passed=passed, tests_total=total,
                correct=evaluated and passed == total, evaluated=evaluated, error=error, code=code, text=text)


def grade_math(text, records):
    m = re.findall(r"答案[:：]\s*(\d+)", text)
    got = int(m[-1]) if m else None
    if got is None:
        nums = re.findall(r"-?\d+", text)
        got_alt = int(nums[-1]) if nums else None
    else:
        got_alt = got
    return dict(task="math", expected=records["answer"], answer=got, answer_fallback=got_alt,
                correct=(got == records["answer"]) or (got is None and got_alt == records["answer"]),
                text=text)


def grade_longread(text, records):
    ok = str(records["expected"]) in text
    return dict(task="longread", expected=records["expected"], correct=ok, text=text)


BUILDERS = {
    "zh-dialogue": (build_zh_dialogue, grade_zh_dialogue, 48),
    "code": (build_code, grade_code, 192),
    "math": (build_math, grade_math, 160),
    "longread": (build_longread, grade_longread, 32),
}


def run_fixture(port, run, task, size, n_predict, timeout_s, direct=False):
    if task in CASES:
        default_n = CASES[task]
    else:
        builder, grader, default_n = BUILDERS[task]
    if n_predict is None:
        n_predict = default_n
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    headers = {"Content-Type": "application/json", "Connection": "close"}

    def post(path, body):
        conn.close()
        conn.request("POST", path, json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(), headers)
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(path, res.status, res.read().decode(errors="replace"))
        return res

    def tokenize(text, bos=False):
        return json.load(post("/tokenize", dict(content=text, add_special=bos, parse_special=False)))["tokens"]

    def archive(name, value):
        (run / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        if direct:
            prompt, records, stop = make_direct(task, post)
        elif task in CASES:
            prompt, records, stop = make_case(task, size, post)
        else:
            prompt, records, stop = builder(tokenize, size)
        if "prompt_text" in records:
            (run / "prompt-source.txt").write_text(records["prompt_text"], encoding="utf-8")
        archive("answers.json", records)
        payload = dict(
            prompt=prompt, n_predict=n_predict, temperature=0, stream=True,
            cache_prompt=False, return_tokens=True, seed=1234, stop=[stop] if stop else [],
        )
        archive("request.json", payload)
        start = monotonic()
        res = post("/completion", payload)
        if "text/event-stream" not in (res.getheader("Content-Type") or ""):
            raise RuntimeError("completion did not return a token stream")
        chunks, ids, first, final = [], [], None, None
        with (run / "response.sse").open("wb") as raw:
            for line in res:
                raw.write(line)
                if not line.startswith(b"data:") or line[5:].strip() in (b"", b"[DONE]"):
                    continue
                part = json.loads(line[5:])
                if part.get("stop"):
                    final = part
                else:
                    chunks.append(part.get("content", ""))
                    ids.extend(part.get("tokens", []))
                    if first is None and (part.get("tokens") or part.get("content")):
                        first = monotonic() - start
        wall = monotonic() - start
        # 在回复完全结束后给正确答案分词，用于复查首次选错的候选排名。
        if os.getenv("DS1214_READ_LOGITS") == "1" and task.startswith("lookup"):
            reference = "|".join(map(str, records["values"]))
            archive("answer-tokens.json", dict(reference=reference, ids=tokenize(reference)))
            if os.getenv("INFERSSD_TRACE_SELECTION_FROM"):
                # 后置补取分词边界，映射原文记录与压缩缓存，不改变实际请求。
                vocab = {}
                for value, original, special in ((records["prompt_text"], prompt, True),
                                                 ("".join(chunks), ids, False)):
                    pieces = json.load(post("/tokenize", dict(content=value, add_special=False,
                                                               parse_special=special, with_pieces=True)))["tokens"]
                    got = [part["id"] for part in pieces]
                    assert got == original[:len(got)] and (not special or len(got) == len(original))
                    for item in pieces:
                        assert vocab.setdefault(item["id"],item["piece"]) == item["piece"]
                archive("read-vocab.json", vocab)
    finally:
        conn.close()
    if final is None:
        raise RuntimeError("no terminal completion event")
    archive("completion.json", final)
    t = final["timings"]
    if t["prompt_n"] != len(prompt) or t["cache_n"] != 0 or final.get("truncated", False):
        raise RuntimeError("engine did not evaluate the complete fresh prompt", t)
    output = "".join(chunks)
    score = score_case(task, output, records) if task in CASES else grader(output, records)
    score.update(
        first_token_s=first,
        wall_s=wall,
        token_ids=ids,
        stop_type=final.get("stop_type"),
        engine=t,
        draft_n=t.get("draft_n"),
        draft_n_accepted=t.get("draft_n_accepted"),
        n_predict=n_predict,
        size=len(prompt) if direct else size, actual_size=len(prompt), requested_size=None if direct else size,
    )
    archive("spec-score.json", score)
    summary = {k: v for k, v in score.items() if k not in ("token_ids", "text")}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", choices=tuple(BUILDERS) + tuple(CASES))
    parser.add_argument("size", type=int)
    parser.add_argument("--n-predict", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--direct", action="store_true", help="直接使用题面，size 只用于确定上下文容量")
    args = parser.parse_args()
    if args.direct and (args.task not in CASES or args.task.startswith('lookup')):
        parser.error("该任务没有直接提问版本")
    run_fixture(args.port, args.run, args.task, args.size, args.n_predict, args.timeout, args.direct)
