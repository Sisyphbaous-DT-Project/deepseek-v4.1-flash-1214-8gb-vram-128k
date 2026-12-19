"""前缀回绕复载逐位比对，原始流、路由与上下文布局都参与校验。"""
import argparse
import json
from pathlib import Path
import re
import runpy

base=Path(__file__).resolve().parent
audit=runpy.run_path(str(base/"audit-logits.py"))
parse=runpy.run_path(str(base/"audit-1214.py"))["parse_rows"]
summary=runpy.run_path(str(base/"summarize-spec-run.py"))["summarize"]
parser=argparse.ArgumentParser()
parser.add_argument("runs",type=Path,nargs="+")
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
out=[]
for d in args.runs:
    records,meta=audit["inspect"](d)
    assert set(meta["pairs"])=={"2367","2560"}
    log=(d/"server.log").read_text(errors="replace").split("| new prompt,")[1:]
    assert len(log)==len(meta["cases"])==6
    data=dict(zip(meta["cases"],log))
    comparisons={}
    for length,(a,b) in meta["pairs"].items():
        n=int(length)
        assert meta["actions"][length+"_save"]["n_saved"]==n==meta["actions"][length+"_restore"]["n_restored"]
        r=audit["compare"](records[a],records[b])
        assert records[a][1]["cache"]==n==records[b][1]["cache"]
        x,y=[parse(data[k],"[ssd_prefill_union]") for k in [a,b]]
        assert len(x)==len(y)==40
        for u,v in zip(x,y):
            assert u["layer"]==v["layer"] and u["ranks"]==v["ranks"]=="6"
            assert int(u["live"])==int(v["live"])==6*int(u["rows"])==6*int(v["rows"])
        for field in ["ids","weights"]:
            r[field+"_diff"]=[int(u["layer"]) for u,v in zip(x,y) if u[field]!=v[field]]
        r["layout"]=[parse(data[k],"[ssd_raw_layout]")[0] for k in [a,b]]
        print(d.name[-6:],length,r["all_equal"],r["ids_equal"],r["ids_diff"][:2],r["weights_diff"][:2],r["layout"])
        comparisons[length]=r
    out.append(dict(name=d.name,comparisons=comparisons,meta=meta,resources=summary(d)))
with args.out.open("x",encoding="utf-8") as f:
    json.dump(out,f,ensure_ascii=False,indent=2)
    f.write("\n")
if any(not (r["all_equal"] and r["ids_equal"] and r["top_equal"]) or r["ids_diff"] or r["weights_diff"]
       for test in out for r in test["comparisons"].values()):
    raise SystemExit(3)
