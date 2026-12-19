"""按相同初始输入和参数合并独立三轮对话，保留模型改写导致的后续输入差异。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

base=Path(__file__).resolve().parent
audit=runpy.run_path(str(base/"audit-dialogue.py"))
stats=runpy.run_path(str(base/"report-repeat.py"))["stats"]


def sample(d):
    info=audit["inspect"](d)
    runs=info["turns"]
    parts=[(d/"command.sh").read_text().replace(d.name,"<RUN>").encode()]
    parts.extend((d/key).read_bytes() for key in ("settings.ssd","hashes.txt","profile.txt",
                                                "multiturn/turn1/request.json","multiturn/turn1/messages.json"))
    # 后续输入含模型生成的历史。校验每次的用户回合与采样参数，另存提示和输出哈希。
    for row in runs[1:]:
        folder=d/"multiturn"/row["label"]
        msg=json.loads((folder/"messages.json").read_bytes())
        request=json.loads((folder/"request.json").read_bytes())
        del request["prompt"]
        parts.append(json.dumps([[x for x in msg if x["role"]=="user"],request],sort_keys=True).encode())
    digest=sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8,"little"))
        digest.update(part)
    total=sum(t["timings"]["predicted_n"] for t in runs)
    ms=sum(t["timings"]["predicted_ms"] for t in runs)
    s=info["resources"]
    assert total>0 and ms>0 and s["decode_total_read_bytes"]==s["decode_read_bytes"]+s["prefetch_reader_bytes"]
    assert s["decode_read_bytes"]==sum(r["decode_demand_bytes"] for r in runs)
    return dict(info,signature=digest.hexdigest(),generated=total,tps=total*1000/ms,
                session_decode_gb_per_token=s["decode_total_read_bytes"]/1e9/total,
                ttft_delta=runs[3]["first"]-runs[2]["first"],
                request_seconds=sum(r["wall"] for r in runs[:3]))


def combine(paths):
    if len({p.resolve() for p in paths})!=len(paths):
        raise ValueError("重复对话目录")
    records=[sample(d) for d in paths]
    if len({x["signature"] for x in records})!=1:
        raise ValueError("命令、构建、用户消息或生成配置不相同")
    turns={}
    for i in range(4):
        items=[x["turns"][i] for x in records]
        turns[items[0]["label"]]=dict(
            distinct_inputs=len({r["request_sha"] for r in items}),
            distinct_outputs=len({r["id_sha"] for r in items}),
            correct=sum(r["correct"] for r in items),strict=sum(r["correct"] and r["format_ok"] for r in items),
            first=stats([r["first"] for r in items]),wall=stats([r["wall"] for r in items]),
            **{k:stats([r["timings"][k] for r in items]) for k in
               ("cache_n","prompt_n","predicted_n","predicted_per_second")})
    return dict(turns=turns,counts={k:sum(x[k] for x in records) for k in ("all_correct","full_reuse","same_final")},
                metrics={k:stats([x[k] for x in records]) for k in
                         ("startup","total","request_seconds","ttft_delta","session_decode_gb_per_token","tps")},
                resources={k:stats([x["resources"][k] for x in records]) for k in
                           ("mem_available_min_gib","vmhwm_max_gib","gpu_used_peak_mib","proc_io_read_gb")},
                records=records)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",nargs="+",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    report=combine(args.runs)
    with args.out.open("x") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print(len(report["records"]),report["counts"])
    for k,x in report["metrics"].items():
        print(k,round(x["mean"],4),x.get("ci95"))
