#!/usr/bin/env python3
"""从模型实际路由与稠密候选复算下一层预测召回和层优先复用上限。"""
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import argparse
import json
import math
import re
import runpy
import struct

root=Path(__file__).resolve().parent
paired=runpy.run_path(str(root/"audit-paired.py"))
geometry=runpy.run_path(str(root/"audit-cache-limit.py"))["geometry"]


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def union_cost(ids, costs, width):
    distinct=volume=0
    # 和实际前导小片一致，从请求尾端按微批切分。
    for end in range(len(ids),0,-width):
        used={e for row in ids[max(0,end-width):end] for e in row}
        distinct+=len(used)
        volume+=sum(costs[e] for e in used)
    return distinct,volume


def frames(path):
    with (path/"routes.bin").open("rb") as r,(path/"routes.bin.hints").open("rb") as h:
        while header:=r.read(16):
            layer,count,k,hidden=struct.unpack("<4i",header)
            il,n,width,target=struct.unpack("<4i",h.read(16))
            assert 0<=layer<40 and il==layer and n==count and count>0 and k==6 and hidden==5120
            assert (target==width==0) or (width in (6,12) and 0<target<=n)
            actual=[row[:6] for row in struct.iter_unpack("<16x6i24x",r.read(64*n))]
            hints=[] if not width else list(struct.iter_unpack(f"<{width}i",h.read(4*width*target)))
            assert len(actual)==n and len(hints)==target
            assert all(len(set(row))==k and 0<=min(row)<=max(row)<384 for row in actual)
            assert all(len(set(row))==width and 0<=min(row)<=max(row)<384 for row in hints)
            yield layer,actual,hints
        assert not h.read(1)


def inspect(path,sizes):
    text=(path/"server.log").read_text(errors="replace")
    before,main=text.split("| new prompt,")
    assert "[ssd_hint_audit] failed" not in text and "[ssd_pair_audit] failed" not in text
    startup=paired["parse"](before,"[ssd_prefill_union]")
    layers=paired["parse"](main,"[ssd_prefill_union]")
    stats,=paired["parse"](text,"reason=destroy_prediction")
    sample=(path/"command.sh").read_text()
    requested=int(re.search(r"\bINFERSSD_PREFILL_HINT_K=(\d+)",sample)[1])
    assert requested in (6,12) and "INFERSSD_AUDIT_HINTS=1 " in sample
    previous=-1
    pending=[]
    hits=[0]*requested
    eligible=0
    visible=Counter()
    reports=[]
    widths=(256,512,1024,2048,4096,8192)
    pieces={w:Counter() for w in widths}
    for pos,((il,actual,hints),call) in enumerate(zip(frames(path),startup+layers,strict=True)):
        assert int(call["layer"])==il and int(call["rows"])==len(actual)
        unique={e for row in actual for e in row}
        assert int(call["union"])==len(unique)
        if hints:
            assert len(hints[0])==requested and il<39
        if il==previous+1 and pending and len(actual)==len(pending):
            cover=Counter()
            for row,forecast in zip(actual,pending,strict=True):
                for j,e in enumerate(forecast):
                    hits[j]+=int(e in row)
            eligible+=len(actual)
            for k in [6,12]:
                if k>requested:continue
                union={e for pred in pending for e in pred[:k]}
                cover[f"known_{k}"]=len(unique & union)
                cover[f"extra_{k}"]=len(union - unique)
            cover["actual"]=len(unique)
            visible.update(cover)
            reports.append(dict(layer=il,count=len(actual),**cover))
        previous,pending=il,hints
        if pos<len(startup):
            continue
        for w in widths:
            count,volume=union_cost(actual,sizes[il],w)
            pieces[w].update(requests=count,bytes=volume)
    assert eligible>0 and int(stats["tokens"])==eligible
    measured=list(map(float,stats["rank_selected"].split(",")))
    assert len(measured)==requested
    assert all(math.isclose(n/eligible,p,abs_tol=0.000501) for n,p in zip(hits,measured,strict=True))
    assert pieces[8192]["requests"]==sum(int(x["union"]) for x in layers)
    assert all(pieces[a]["bytes"]>=pieces[b]["bytes"] for a,b in zip(widths,widths[1:]))
    return dict(name=path.name,k=requested,eligible=eligible,hits=hits,layer_summary=visible,groups=reports,
                actual_slots=6*sum(int(x["rows"]) for x in layers),layer_reuse=pieces,
                recall6=sum(hits[:6])/(6*eligible),recall_all=sum(hits)/(6*eligible),
                route_sha=digest(path/"routes.bin"),hint_sha=digest(path/"routes.bin.hints"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--facts",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    sizes,_=geometry(json.loads(args.facts.read_bytes()))
    data=[inspect(d,sizes) for d in args.runs]
    assert [x["k"] for x in data]==[6,12]
    assert (args.runs[0]/"multiturn/root/request.json").read_bytes()==(args.runs[1]/"multiturn/root/request.json").read_bytes()
    for first,second in zip(frames(args.runs[0]),frames(args.runs[1]),strict=True):
        assert first[:2]==second[:2] and len(first[2])==len(second[2])
        assert all(p==q[:6] for p,q in zip(first[2],second[2],strict=True))
    with args.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for item in data:
        print(item["name"][-6:],item["k"],item["eligible"],round(item["recall6"],4),round(item["recall_all"],4))
