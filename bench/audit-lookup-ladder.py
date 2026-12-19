"""逐请求复核上下文切换、实际物理分组和解码 CPU 算子区间。"""
from collections import Counter
from pathlib import Path
import argparse
import json
import re
import runpy
import shlex

base=Path(__file__).resolve().parent
attn=runpy.run_path(str(base/"audit-attn.py"))
read=runpy.run_path(str(base/"audit-read-answer.py"))["inspect"]
summary=runpy.run_path(str(base/"summarize-spec-run.py"))["summarize"]
parse=attn["parse"]


def profile(text,threshold):
    items=parse(text,"[ssd_cpu_op]")
    assert bool(items)==bool(threshold)
    elapsed=Counter()
    for row in items:
        assert int(row["us"])>=threshold
        name=re.sub(r"[-.]\d+$","",row.get("name","unnamed"))
        elapsed[row["op"]+"/"+name]+=int(row["us"])
    return dict(events=len(items),cpu_us=sum(elapsed.values()),by_name=dict(elapsed.most_common()))


def inspect(d):
    cmd=(d/"command.sh").read_text()
    env=dict(t.split("=",1) for t in shlex.split(cmd) if "=" in t)
    threshold=int(env.get("INFERSSD_CPU_OP_PROFILE_US","0"))
    assert env["INFERSSD_TRACE_FA"]=="1" and env["GGML_FA_SPARSE_IDX"]=="1"
    logs=(d/"server.log").read_text(errors="replace").split("| new prompt,")[1:]
    lengths=(2048,8192,16384,32768,2048)
    assert len(logs)==len(lengths)
    assert not (d/"watchdog.log").read_text().strip() and not (d/"gpu-sampler.log").read_text().strip()
    events=[json.loads(line) for line in (d/"telemetry.jsonl").open()]
    starts=[i for i,e in enumerate(events) if e["ev"]=="ssd.prefill.graph"]
    assert len(starts)==len(lengths)
    rows=[]
    for i,(log,n,start,end) in enumerate(zip(logs,lengths,starts,starts[1:]+[len(events)])):
        folder=d/"multiturn"/str(i)
        proof=read(folder)
        req=json.loads((folder/"request.json").read_bytes())
        result=json.loads((folder/"spec-score.json").read_bytes())
        finish=json.loads((folder/"completion.json").read_bytes())
        t=finish["timings"]
        assert t==result["engine"] and t["cache_n"]==0 and not req["cache_prompt"] and not finish.get("truncated")
        assert t["prompt_n"]==len(req["prompt"])==n==proof["prompt_n"]
        assert t["predicted_n"]==len(proof["ids"])
        prefix=attn["real"]["audit"]["prefill_layers"](log)
        parts=parse(log,"[ssd_pair] event=submit mode=shared")
        groups=[int(p["rows"]) for p in prefix if int(p["layer"])==0]
        assert sum(groups)==n
        first=attn["real"]["check_groups"](groups,prefix,cmd,None,parts)
        row=dict(n=n,prompt_n=n,p02_first=first,groups=groups,proof=proof,first=result["first_token_s"],
                 pp=t["prompt_per_second"],tg=t["predicted_per_second"],wall=result["wall_s"])
        chunks=log.split("[ssd_fa_graph]")[1:]
        graphs=[{k:int(v) for k,v in x.items()} for x in parse(log,"[ssd_fa_graph]")]
        attn["verify_layout"](log,row,env,graphs,True)
        tail=graphs[len(groups):]
        assert len(tail)==t["predicted_n"]-1 and len(tail)>0
        assert all(g["rows"]==1 and g["sparse"]==40 and 0<=g["packed"]<=38 for g in tail)
        while_decode=events[start:end]
        physical=[x for x in while_decode if x["ev"]=="ssd.place.layer" and x["decode"]]
        assert len(physical)==40*len(tail)
        assert all(x["success"] and x["layer"]==k%40 for k,x in enumerate(physical))
        row.update(packed=[g["packed"] for g in tail],kv=[g["kv"] for g in tail],
                   read_gb=sum(x["read_bytes"] for x in physical)/1e9,expert_us=sum(x["wall_us"] for x in physical),
                   decode_ms=t["predicted_ms"],ops=profile("\n".join(chunks[len(groups):]),threshold))
        rows.append(row)
    assert (d/"multiturn/0/request.json").read_bytes()==(d/"multiturn/4/request.json").read_bytes()
    return dict(run=d.name,rows=rows,cmd=cmd,threshold=threshold,
                minimum=int(env.get("INFERSSD_GATHER_MIN_HISTORY","0")),resources=summary(d),
                startup=float((d/"ready.time").read_text())-float((d/"launch.time").read_text()),
                total=float((d/"client-end.time").read_text())-float((d/"launch.time").read_text()))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",nargs="+",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    data=[inspect(d) for d in args.runs]
    for d in args.runs[1:]:
        for f in ["hashes.txt","settings.ssd"]+[f"multiturn/{i}/request.json" for i in range(5)]:
            assert (args.runs[0]/f).read_bytes()==(d/f).read_bytes()
    with args.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for r in data:
        for x in r["rows"]:
            print(r["run"][-6:],x["n"],x["proof"]["exact"],min(x["packed"]),max(x["packed"]),
                  round(x["pp"],2),round(x["tg"],3),x["ops"]["events"])
