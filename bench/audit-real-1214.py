"""基于完整 SSE 重算分数，同时核对验证、原始遥测及请求是否一致。"""
import argparse
import json
from pathlib import Path
import re
import runpy
from real_cases import ANSWER, BOS, CASES, USER, direct_task, score_case

audit = runpy.run_path(str(Path(__file__).with_name("audit-1214.py")))


def check_groups(groups, routes, command, serial=None, shared=None):
    """按请求终点计算每一层真正需要的 MoE 行，逐条核对执行序列。"""
    match = re.search(r"(?:^|\s)INFERSSD_P02_REQUEST_LAYERS=(\d+)(?:\s|$)", command)
    first = int(match[1]) if match else 40
    assert first == 40 or 20 <= first < 40, first
    expected = []
    guard = "INFERSSD_P02_WHOLE_BATCH=2 " in command
    whole = guard or "INFERSSD_P02_WHOLE_BATCH=1 " in command
    boundaries = {int(p["start"]):p for p in (serial or shared or [])}
    remaining = sum(groups)
    for i, size in enumerate(groups):
        widths = [size]
        part = boundaries.get(sum(groups[:i]))
        if serial:
            assert part == serial[i]
        if part and (serial or whole):
            tile, count = int(part["micro"]), int(part["pieces"])
            assert tile > 1 and 2 <= count <= 8 and int(part["rows"]) == size
            widths = [size - (count-1)*tile] + [tile]*(count-1)
            assert 1 < widths[0] <= tile
        remaining -= size
        clip = not guard or (not remaining and part is not None)
        # 从实际提交的微批逐个向前纳入完整历史，独立于引擎的取整公式。
        need = {}
        if guard and clip:
            width_needed = 2
            for il in range(39, first-1, -1):
                covered = 0
                for w in reversed(widths):
                    covered += w
                    if covered >= width_needed:
                        break
                need[il] = covered
                width_needed = covered + 127
        for layer in range(40):
            left = size + remaining
            combined = 0
            for width in widths:
                left -= width
                rows = width
                if clip and layer >= first and width > 1:
                    # 末层共享分支保留两行，路由只取最后一行。之前每层窗口再向前扩 127 行。
                    rows = max(0, min(rows, need.get(layer, 2 + (39 - layer) * 127) - left))
                    if whole and rows:
                        rows = width
                    elif layer == 39 and rows:
                        rows = 1
                if rows and serial:
                    expected.append((layer, rows))
                else:
                    combined += rows
            if combined:
                expected.append((layer, combined))
    actual = [(int(r["layer"]), int(r["rows"])) for r in routes]
    for i, (got, want) in enumerate(zip(actual, expected)):
        assert got == want, (i, got, want, groups, first)
    assert len(actual) == len(expected), (len(actual), len(expected), groups, first)
    return first


def examine(d):
    info = audit["check"](d)
    score = json.loads((d / "spec-score.json").read_bytes())
    answer = json.loads((d / "answers.json").read_bytes())
    req = json.loads((d / "request.json").read_bytes())
    task = score["task"]
    assert task in CASES and score["actual_size"] == len(req["prompt"])
    if answer.get("direct"):
        assert score["requested_size"] is None and score["size"] == len(req["prompt"])
        assert answer["rows"] == 0 and not task.startswith("lookup")
        question, expected = direct_task(task)
        assert answer["messages"] == [dict(role="user",content=question)]
        assert answer["prompt_text"] == BOS + USER + question + ANSWER
        assert all(answer[k]==v for k,v in expected.items())
        info["direct"] = True
    else:
        assert score["requested_size"] == len(req["prompt"])
    assert req["prompt"][0:2] == [0,128803] and req["prompt"][-2:] == [128804,128822]
    assert answer["prompt_text"] == (d / "prompt-source.txt").read_text()
    assert not req["cache_prompt"] and req["temperature"] == 0 and req["seed"] == 1234
    items = [json.loads(line[5:]) for line in (d/"response.sse").read_bytes().splitlines()
             if line.startswith(b"data:") and line[5:].strip() not in (b"",b"[DONE]")]
    text = "".join(it.get("content", "") for it in items[:-1])
    assert items[-1]["stop_type"] == score["stop_type"] and text == score["text"]
    assert info["emitted_ids"] == info["predicted_n"] <= req["n_predict"]
    check = score_case(task, text, answer)
    for k, v in check.items():
        assert v == score[k], (k,v,score[k])
    log = (d/"server.log").read_text(errors="replace")
    routes = audit["parse_rows"](log.split("| new prompt,")[-1], "[ssd_prefill_union]")
    assert routes and info["groups"]
    logical = audit["prefill_layers"](log.split("| new prompt,")[-1])
    serial = audit["parse_rows"](log.split("| new prompt,")[-1], "[ssd_pair] event=submit mode=serial")
    if serial:
        # 逐片消费时，同层有多个专家节点，但只提交一次共享调度图。
        assert "INFERSSD_PAIRED_PREFILL=serial" in info["command"]
        info["expert_first_layer"] = info["groups"]
        info["groups"] = [int(x["rows"]) for x in serial]
        assert sum(info["groups"]) == info["prompt_n"] == sum(info["expert_first_layer"])
    shared = audit["parse_rows"](log.split("| new prompt,")[-1], "[ssd_pair] event=submit mode=shared")
    info["p02_first"] = check_groups(info["groups"], logical, info["command"], serial, shared)
    info["layer_calls"] = len(routes)
    assert all(0 < int(r["union"]) <= int(r["separate"]) <= int(r["live"]) for r in routes)
    block = audit["parse_rows"](log, "speculative block audit:")
    delta = audit["parse_rows"](log, "speculative delta commit:")
    for row in delta:
        assert int(row["C"]) - int(row["P"]) == int(row["keep_rows"])
        assert int(row["C"]) - 1 == int(row["pos_max"])
        assert int(row["verify_last"]) - int(row["pos_max"]) == int(row["dropped_rows"])
    costs = audit["parse_rows"](log, "[ssd_draft_cost] source=")
    if costs:
        assert [(int(r["proposed"]),int(r["accepted"])) for r in costs if int(r["proposed"])] == [
            (int(r["proposed"]),int(r["accepted"])) for r in block]
    assert not (d/"gpu-sampler.log").read_text().strip()
    assert int((d/"resources.tsv").read_text().splitlines()[-1].split()[0]) >= int(float((d/"client-end.time").read_text()))
    cmd = (d/"command.sh").read_text()
    mode = re.search(r"INFERSSD_DRAFT_POLICY=(\w+)", cmd)
    arm = mode[1] if mode else ("plain" if "--spec-type none" in cmd else "fixed")
    if "--spec-type suffix" in cmd:
        arm = "history"
    restored = [r for r in delta if int(r["C"]) % 2 and int(r["dropped_rows"]) >= 2]
    info.update(arm=arm, score=check, stop=score["stop_type"], requested_output=req["n_predict"],
                restored_rows=len(restored), fallback_count=log.count("speculative delta commit unavailable"),
                delta_ms=sum(float(r["trim_ms"]) for r in delta),
                draft_sources_time_ms={s:sum(float(r["step_ms"]) for r in costs if r["source"] == s)
                    for s in info["draft_sources"]}, empty_draft_ms=sum(float(r["draft_ms"]) for r in costs
                    if r["source"] == "dspark" and not int(r["proposed"])))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [examine(d) for d in args.runs]
    assert len(set(row["attempt"] for row in rows)) == len(rows)
    for task in {r["score"]["task"] for r in rows}:
        assert len(set(row["input_digest"] for row in rows if row["score"]["task"] == task)) == 1
    for row in rows:
        print(row["attempt"][-6:],row["score"]["task"],row["arm"],row["score"]["correct"],
              row["score"]["format_ok"],row["stop"],row["emitted_ids"],round(row["predicted_per_second"],3),
              round(row["wall_s"],2),row["decode_total_gb_per_token"],row["partial"],row["delta_commits"],
              row["restored_rows"],row["fallback_count"])
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(rows,f,ensure_ascii=False,indent=2)
        f.write("\n")
