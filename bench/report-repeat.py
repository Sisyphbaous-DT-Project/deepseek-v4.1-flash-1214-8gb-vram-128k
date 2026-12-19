#!/usr/bin/env python3
"""只合并同命令、设置、校验清单和请求的进程级重复，保留失败评分与全部输出摘要。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import mean, stdev

BASE = Path(__file__).resolve().parent
REAL = runpy.run_path(str(BASE/"audit-real-1214.py"))
ATTN = runpy.run_path(str(BASE/"audit-attn.py"))
FIELDS = ("prompt_per_second", "predicted_per_second", "first_token_s", "wall_s",
          "startup_to_health_s", "launch_to_client_end_s", "decode_total_gb_per_token",
          "decode_gb_per_token","decode_wait_io_ms_per_token","prefill_total_read_bytes",
          "proc_io_read_gb","vmhwm_max_gib","mem_available_min_gib","gpu_used_peak_mib")


def t95(df):
    # 以 x=sqrt(df) tan(a) 代换，t 分布中心区间概率为 cos(a)^(df-1) 的积分比。
    def area(angle):
        power = df - 1
        c, s = math.cos(angle), math.sin(angle)
        acc = s if power % 2 else angle
        for k in range(2 + power % 2, power+1, 2):
            acc = (s*c**(k-1) + (k-1)*acc)/k
        return acc
    low, high = 0., math.pi/2
    goal = .95*area(high)
    for _ in range(60):
        mid = (low+high)/2
        if area(mid) < goal:
            low = mid
        else:
            high = mid
    return math.sqrt(df)*math.tan((low+high)/2)


def stats(data):
    n = len(data)
    if not n:
        return None
    center = mean(data)
    result = dict(n=n,mean=center,low=min(data),high=max(data))
    if n > 1:
        sd = stdev(data)
        width = t95(n-1)*sd/math.sqrt(n)
        result.update(sd=sd, variance=sd*sd, ci95=[center-width,center+width])
    return result


def read_run(path):
    task = json.loads((path/"spec-score.json").read_bytes())["task"]
    cmd = (path/"command.sh").read_text()
    if task in REAL["CASES"]:
        row = (ATTN["inspect"](path, True) if "INFERSSD_TRACE_FA=1 " in cmd else REAL["examine"](path))
        row["accepted_answer"] = bool(row["correct"] and row["format_ok"])
    else:
        row = REAL["audit"]["check"](path)
        row["accepted_answer"] = row.get("content_correct") == row.get("total") and bool(row.get("total"))
    # 单次摘要只显示四位小数，聚合前从字节计数还原，避免把显示精度当统计精度。
    for metric, source in (("decode_total_gb_per_token","decode_total_read_bytes"),
                           ("decode_gb_per_token","decode_read_bytes")):
        if row.get(source) is not None and row.get("predicted_n"):
            exact = row[source] / 1e9 / row["predicted_n"]
            if row.get(metric) is not None:
                assert abs(row[metric]-exact) <= 0.0000500001
            row[metric] = exact
    digest = hashlib.sha256()
    for part in (cmd.replace(path.name,"<RUN>").encode(), (path/"settings.ssd").read_bytes(),
                 (path/"hashes.txt").read_bytes(), (path/"request.json").read_bytes()):
        digest.update(len(part).to_bytes(8,"little"))
        digest.update(part)
    row["repeat_signature"] = digest.hexdigest()
    return row


def combine(paths):
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("重复目录")
    rows = [read_run(d) for d in paths]
    if len({r["repeat_signature"] for r in rows}) != 1 or len({r["input_digest"] for r in rows}) != 1:
        raise ValueError("输入、命令、模型设置或构建校验清单有差异，不能合并")
    return dict(count=len(rows), task=rows[0]["task"], signature=rows[0]["repeat_signature"],
                correct=sum(r["accepted_answer"] for r in rows),
                unique_outputs=len({r["output_digest"] for r in rows}),
                statistics={k:stats([r[k] for r in rows if r.get(k) is not None]) for k in FIELDS}, runs=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("runs", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    opts=cli.parse_args()
    result=combine(opts.runs)
    print(result["task"],result["count"],"correct",result["correct"],"outputs",result["unique_outputs"])
    for key in ("prompt_per_second","predicted_per_second","decode_total_gb_per_token","first_token_s"):
        s = result["statistics"][key]
        if s:
            print(key, *[round(v,5) for v in (s["mean"],s.get("sd",0),*s.get("ci95",[]))])
    with opts.out.open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write("\n")
