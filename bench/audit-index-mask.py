#!/usr/bin/env python3
"""复算前置候选掩码与原始路径的逐位比较，排除加载探测和预填图。"""
from pathlib import Path
import argparse, json, runpy

attn=runpy.run_path(str(Path(__file__).with_name("audit-attn.py")))
parse=attn["parse"]


def verify(path):
    r=attn["inspect"](path)
    assert all(flag in r["command"] for flag in ("INFERSSD_CANDIDATE_EARLY=1 ","INFERSSD_VERIFY_CANDIDATES=1 "))
    log=(path/"server.log").read_text(errors="surrogateescape").split("| new prompt,")[-1]
    results=[]
    for line in log.splitlines():
        if "[ssd_fa_graph]" in line:
            results.append([])
        if "[ssd_index_compare]" in line:
            event,=parse(line,"[ssd_index_compare]")
            results[-1].append(dict(layer=int(event["name"].removeprefix("idx_compare-")),
                count=int(event["count"]), different=int(event["different"]),
                nonfinite=int(event["nonfinite"]), masked=int(event["masked"]), max_abs=float(event["max_abs"])))
    n=len(r["fa_prefill"])
    assert not any(results[:n])
    assert all(not (g["early_cpu"] or g["early_other"]) for g in r["fa_prefill"])
    assert len(results)-n == len(r["fa_decode"]) > 0
    for graph, comparisons in zip(r["fa_decode"],results[n:]):
        assert graph["early_cpu"] + graph["early_other"] == 4
        assert sorted(v["layer"] for v in comparisons)==[24,28,32,36]
        for v in comparisons:
            assert v["count"]>16384*graph["rows"] and 0 < v["count"]-v["masked"] <= 16384*graph["rows"]
    flat=[v for group in results for v in group]
    r.update(index_stages=results[n:], elements=sum(v['count'] for v in flat),
             retained=sum(v['count']-v['masked'] for v in flat),
             different=sum(v['different'] for v in flat), nonfinite=sum(v['nonfinite'] for v in flat),
             max_abs=max(v['max_abs'] for v in flat))
    return r


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("runs",nargs="+",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    rows=[verify(p) for p in args.runs]
    for r in rows:
        print(r["run"][-6:],r["arm"],r["correct"],r["format_ok"],r["elements"],r["retained"],
              r["different"],r["nonfinite"],r["max_abs"])
    with args.out.open("x",encoding="utf8") as out:
        json.dump(rows,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write("\n")
    assert all(r["different"]==0 and r["nonfinite"]==0 and r["max_abs"]==0 for r in rows)
