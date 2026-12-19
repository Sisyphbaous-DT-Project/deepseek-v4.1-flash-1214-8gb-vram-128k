#!/usr/bin/env python3
"""Three-turn exact prefix reuse client for a live /tokenize + /completion server."""
import argparse
import http.client
import json
import os
from pathlib import Path
from time import monotonic


def post_json(port, path, body, timeout):
    data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, data, {"Content-Type": "application/json"})
        res = conn.getresponse()
        raw = res.read()
        if res.status != 200:
            raise RuntimeError(f"{path} HTTP {res.status}: {raw[:500]!r}")
        return json.loads(raw)
    finally:
        conn.close()


def tokenize(port, text, timeout):
    return post_json(port, "/tokenize", dict(content=text, add_special=False, parse_special=False), timeout)["tokens"]


def completion(port, out_dir, prompt, cache_prompt, n_predict, timeout):
    out_dir.mkdir(parents=True, exist_ok=False)
    body = json.dumps(dict(prompt=prompt, n_predict=n_predict, temperature=0, seed=1234,
                           ignore_eos=True, cache_prompt=cache_prompt, stream=True,
                           return_tokens=True, n_probs=int(os.getenv("P04_PROBS", "0"))), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    (out_dir / "request.json").write_bytes(body)
    start = monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
    res = conn.getresponse()
    if res.status != 200 or "text/event-stream" not in (res.getheader("Content-Type") or ""):
        (out_dir / "http-error.bin").write_bytes(res.read())
        conn.close()
        raise RuntimeError(f"/completion HTTP {res.status}")
    out, chunks, first, final = [], [], None, None
    with (out_dir / "response.sse").open("wb") as raw:
        for line in res:
            raw.write(line)
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data in (b"", b"[DONE]"):
                continue
            part = json.loads(data)
            if part.get("stop"):
                final = part
            else:
                chunks.append(part.get("content", ""))
                out.extend(part.get("tokens", []))
                if first is None and (part.get("tokens") or part.get("content")):
                    first = monotonic() - start
    conn.close()
    wall = monotonic() - start
    if final is None:
        raise RuntimeError("missing terminal completion event")
    (out_dir / "completion.json").write_text(json.dumps(final, ensure_ascii=False) + "\n", encoding="utf-8")
    t = final["timings"]
    return dict(tokens=out, text="".join(chunks), cache_n=t["cache_n"], prompt_n=t["prompt_n"],
                predicted_n=t["predicted_n"], draft_n=t.get("draft_n"),
                draft_n_accepted=t.get("draft_n_accepted"), id_slot=final.get("id_slot"),
                tokens_cached=final.get("tokens_cached"),
                stop_type=final.get("stop_type"), first_token_s=first, wall_s=wall, timings=t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-predict", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    P1 = "System: 你是一个严谨、简洁的中文助手。\nUser: 请用三点说明为什么固态硬盘的顺序读取适合大模型权重流式加载。\nAssistant:"
    Q2 = "\nUser: 请把上面的内容压缩成两句，保留最关键的原因。\nAssistant:"
    Q3 = "\nUser: 最后用一句话给出结论，并保留一个数字。\nAssistant:"
    p1 = tokenize(args.port, P1, args.timeout)
    q2 = tokenize(args.port, Q2, args.timeout)
    q3 = tokenize(args.port, Q3, args.timeout)
    turns = []
    r1 = completion(args.port, args.out / "turn1", p1, False, args.n_predict, args.timeout)
    turns.append(dict(label="turn1_root", prompt_len=len(p1), result=r1))
    prompt2 = p1 + r1["tokens"] + q2
    r2 = completion(args.port, args.out / "turn2_warm", prompt2, True, args.n_predict, args.timeout)
    turns.append(dict(label="turn2_warm", prompt_len=len(prompt2), result=r2))
    prompt3 = prompt2 + r2["tokens"] + q3
    r3w = completion(args.port, args.out / "turn3_warm", prompt3, True, args.n_predict, args.timeout)
    turns.append(dict(label="turn3_warm", prompt_len=len(prompt3), result=r3w))
    r3c = completion(args.port, args.out / "turn3_cold", prompt3, False, args.n_predict, args.timeout)
    turns.append(dict(label="turn3_cold", prompt_len=len(prompt3), result=r3c))
    complete = all(len(r["tokens"]) == r["predicted_n"] == args.n_predict
                   and r["stop_type"] == "limit" and r["first_token_s"] is not None
                   for r in (r1, r2, r3w, r3c))
    same_slot = r1["id_slot"] is not None and len({t["result"]["id_slot"] for t in turns}) == 1
    # The final sampled token of a completion is returned before it is evaluated
    # into KV, so the next request re-evaluates exactly that one token plus Q.
    root_exact = (r1["cache_n"] == 0 and r1["prompt_n"] == len(p1)
                  and r1["tokens_cached"] == len(p1) + len(r1["tokens"]) - 1)
    warm2_expected = len(p1) + len(r1["tokens"]) - 1
    warm3_expected = len(prompt2) + len(r2["tokens"]) - 1
    warm2_exact = r2["cache_n"] == warm2_expected and r2["prompt_n"] == len(q2) + 1
    warm3_exact = r3w["cache_n"] == warm3_expected and r3w["prompt_n"] == len(q3) + 1
    cold3_exact = r3c["cache_n"] == 0 and r3c["prompt_n"] == len(prompt3)
    outputs_equal = r3w["tokens"] == r3c["tokens"]
    first_diff = next((i for i, (a, b) in enumerate(zip(r3w["tokens"], r3c["tokens"])) if a != b),
                      None if outputs_equal else min(len(r3w["tokens"]), len(r3c["tokens"])))
    verified = (same_slot and root_exact and warm2_exact and warm3_exact and cold3_exact
                and outputs_equal and complete)
    summary = dict(verified=verified, complete=complete, same_slot=same_slot, root_tokens_cached=r1["tokens_cached"],
                   root_exact=root_exact,
                   warm2_expected_cache=warm2_expected, warm2_cache_n=r2["cache_n"], warm2_prompt_n=r2["prompt_n"], warm2_q2=len(q2),
                   warm3_expected_cache=warm3_expected, warm3_cache_n=r3w["cache_n"], warm3_prompt_n=r3w["prompt_n"], warm3_q3=len(q3),
                   cold3_cache_n=r3c["cache_n"], cold3_prompt_n=r3c["prompt_n"], full3=len(prompt3),
                   outputs_equal=outputs_equal, first_diff=first_diff,
                   turn3_warm_tokens=r3w["tokens"], turn3_cold_tokens=r3c["tokens"],
                   turns=[dict(label=t["label"], prompt_len=t["prompt_len"], id_slot=t["result"]["id_slot"],
                               cache_n=t["result"]["cache_n"], prompt_n=t["result"]["prompt_n"],
                               tokens_cached=t["result"]["tokens_cached"],
                               predicted_n=t["result"]["predicted_n"], draft_n=t["result"]["draft_n"],
                               draft_n_accepted=t["result"]["draft_n_accepted"],
                               first_token_s=t["result"]["first_token_s"], wall_s=t["result"]["wall_s"],
                               text=t["result"]["text"])
                          for t in turns])
    (args.out / "multiturn.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("turn3_warm_tokens", "turn3_cold_tokens")}, ensure_ascii=False))
    return 0 if verified else 3


if __name__ == "__main__":
    raise SystemExit(main())
