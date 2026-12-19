"""从交付包中已校验的证据重建离线实验对照页。只使用 Python 标准库。"""
from hashlib import sha256
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
EVIDENCE = BASE / "evidence"
SERIES = {
    "集成版验证": ["503-final128", "504-final64", "507-final8", "501-paths"],
    "缓存容量": ["491-volumes", "494-capacity"],
    "主存与预读深度": ["493-matrix", "497-depth"],
    "跨阶段留存": ["492-retention", "495-retention"],
    "长文检索": ["444-read-repeat", "466-rss", "459-128k", "496-history"],
    "动态草稿": ["475-unique", "477-fix", "478-recheck", "479-alarms", "480-steps", "481-note",
              "482-budget", "483-copy"],
    "预读策略": ["490-traffic"],
}
TASKS = {
    "lookup": "清单检索", "lookup-alt": "清单检索 · 另卷", "copy-exact": "逐行复制",
    "code-unique": "不同整数次大值", "code-fix": "修复最长连续段", "code-windows": "告警窗口",
    "math-recheck": "复核计算", "math-batch-steps": "分步计算", "math-stock": "库存计算", "note": "中文交接",
}
CASES = {
    "6CXHNx": "保留文件页", "BLqsW7": "分批释放文件页", "ZP5K0Z": "稀疏注意力",
    "xudERg": "8K · 集成开发版", "OQ25ZT": "8K · 最终构建与草稿",
    "NcJG4c": "64K · 最终构建", "HqqI0r": "128K · 最终构建",
}


def variant(section, r):
    cmd = r["command"]
    key = r["attempt"][-6:]
    if key in CASES:
        return CASES[key]
    policy = "普通"
    if r["spec_type"] == "draft-dspark":
        policy = ("动态规划" if "INFERSSD_DRAFT_POLICY=cost_dp " in cmd else
                  "实测成本" if "INFERSSD_DRAFT_POLICY=measured " in cmd else "固定草稿")
    if r["spec_type"] == "suffix":
        policy = "历史 " + re.search(r"--spec-draft-n-max (\d+)", cmd)[1]
    if section in ("缓存容量","主存与预读深度"):
        ram = r["cache"]["budget_bytes"]/2**30
        return f'{policy} · {ram:g} GiB · 深度 {r["depth"]}'
    if section == "预读策略":
        opts = r["options"]
        depth = int(opts.get("SINGLE", r["depth"]))
        label = f'{r["cache"]["budget_bytes"]/2**30:g} GiB · '
        if not depth:
            return label + "关闭"
        return label + f'{r["readers"]} 线程 · 深度 {depth}' + (" · 校准" if opts.get("CALIBRATE") else " · 局部" if opts.get("LOCAL") else "")
    if section == "跨阶段留存":
        names = ["保留 16", "近期 64", "整块计频"]
        flags = ["CARRY_PER_LAYER", "PREFILL_RECENT_ROWS", "CACHE_BLOCK_HEAT"]
        return " + ".join(n for n,k in zip(names, flags) if "INFERSSD_"+k+"=" in cmd) or "基线"
    if r["task"] == "lookup-alt":
        return ("历史排序" if "INFERSSD_PREFILL_HISTORY=rank " in cmd else
                "半数门槛" if "INFERSSD_PREFILL_HISTORY=half " in cmd else "原顺序")
    return policy


def make_row(section, source, n, r):
    length = r["predicted_n"]
    demand, extra = r["decode_read_bytes"], r["prefetch_reader_bytes"]
    if length <= 0 or demand < 0 or extra < 0 or demand + extra != r["decode_total_read_bytes"]:
        raise ValueError(f"{source}[{n}] 专家读量不符")
    valid = r.get("correct")
    if r.get("total") is not None:
        score = f'{r["content_correct"]}/{r["total"]}'
        ok = r["content_correct"] == r["total"] and valid is not False
        if ok is False and r["content_correct"] == r["total"]:
            score += " · 格式不符"
    elif isinstance(valid, bool):
        ok = valid
        score = "通过" if ok else "未通过"
    else:
        raise ValueError(f"{source}[{n}] 缺少判分")
    return dict(group=section, task=TASKS[r["task"]], size=r["prompt_n"], count=length,
                label=variant(section, r), id=r["attempt"][-6:], file=source, index=n,
                pp=r["prompt_per_second"], tg=r["predicted_per_second"], ttft=r["first_token_s"],
                req=r["wall_s"], full=r["launch_to_client_end_s"], boot=r["startup_to_health_s"],
                wait=r.get("wait_ms_per_token",r["decode_wait_io_ms_per_token"]),
                ram=r["vmhwm_max_gib"], vram=r["gpu_used_peak_mib"], demand=demand/1e9/length,
                extra=extra/1e9/length, io=(demand+extra)/1e9/length, score=score, ok=ok,
                input=r["input_digest"][:12], output=r["output_digest"][:12],
                expected=r.get("score",{}).get("expected"),answer=r.get("score",{}).get("text",""))


def main():
    index = {}
    for line in (EVIDENCE/"files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        index[name] = digest
    def load(name):
        raw = (EVIDENCE/name).read_bytes()
        if sha256(raw).hexdigest()!=index[name]:
            raise ValueError(f"证据校验失败 {name}")
        return json.loads(raw)

    samples = load("CP498-copy-spans.json")
    index_by_run = {}
    for label, records in SERIES.items():
        for record in records:
            name = f"CP{record}.json"
            content = load(name)
            rows = content if isinstance(content, list) else content["runs"]
            for i, row in enumerate(rows):
                point = make_row(label, name, i, row)
                if row["task"]=="copy-exact":
                    sample = samples["outputs"].get(row["output_digest"])
                    if sample:
                        point["answer"] = sample["text"]
                        point["sample"] = "CP498-copy-spans.json"
                uid = point["id"]
                previous = index_by_run.get(uid)
                if previous and any(previous[k]!=v for k,v in point.items() if k not in ("file","index")):
                    raise ValueError(f"重复编号的记录不一致 {uid}")
                index_by_run[uid] = point
    data = list(index_by_run.values())
    if not data:
        raise ValueError("没有记录")
    html = (BASE/"results-template.html").read_text(encoding="utf-8")
    if html.count("/*RESULTS*/") != 1:
        raise ValueError("模板缺少唯一的数据标记")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("<", "\\u003c")
    out = BASE/"benchmarks.html"
    if out.is_symlink() or (out.exists() and "<!-- DS1214 BENCH -->" not in out.read_text(encoding="utf-8")):
        raise FileExistsError(out)
    out.write_bytes(html.replace("/*RESULTS*/", text).encode())
    print(f"{len(data)} 条实测，{sum(not r['ok'] for r in data)} 条未全部通过")


if __name__ == "__main__":
    main()
