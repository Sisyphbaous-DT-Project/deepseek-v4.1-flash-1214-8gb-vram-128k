"""核对双微批图的实际调度、逐行输入、Top-6、专家输出及完整词表。"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import struct

base=Path(__file__).resolve().parent
audit=runpy.run_path(str(base/"audit-logits.py"))
general=runpy.run_path(str(base/"audit-1214.py"))
parse=general["parse_rows"]
summary=runpy.run_path(str(base/"summarize-spec-run.py"))["summarize"]


def routes(run):
    # 逐行存储输入摘要、输出摘要、6 个 ID、6 个 FP32 位模式。
    rows=defaultdict(list)
    counts=[]
    with (run/"routes.bin").open("rb") as f:
        while header:=f.read(16):
            layer,count,k,width=struct.unpack("<4i",header)
            assert 0<=layer<40 and count>0 and k==6 and width==5120, (layer,count,k,width)
            counts.append((layer,count))
            for _ in range(count):
                row=f.read(64)
                before,after,*rest=struct.unpack("<QQ6i6f",row)
                assert len(set(rest[:6]))==6 and all(0<=i<384 for i in rest[:6])
                assert all(math.isfinite(w) for w in rest[6:])
                rows[layer].append((row[0:8],row[16:40],row[40:64],row[8:16]))
    assert set(rows.keys())==set(range(40))
    return dict(rows),counts


def check_partitions(layers, raw):
    # 最多八个微批，独立穷举合法相邻切法，不调用引擎的动态规划。
    offsets = defaultdict(int)
    for node in layers:
        layer, count = node["layer"], node["rows"]
        start = offsets[layer]
        offsets[layer] += count
        if "segments" not in node:
            continue
        parts = node["segments"]
        width = parts[0]["micro"]
        cap = parts[0]["limit"]
        edges = [0] + sorted(range(count, 0, -width))
        assert len(edges) <= 9
        expert_sets = []
        for left,right in zip(edges,edges[1:]):
            expert_sets.append(set(i for r in raw[layer][start+left:start+right] for i in struct.unpack("<6i",r[1])))
        sizes = {(i,j):len(set().union(*expert_sets[i:j]))
                 for i in range(len(expert_sets)) for j in range(i+1,len(edges))}
        for p in parts:
            i,j = [edges.index(x) for x in (p["offset"],p["offset"]+p["length"])]
            assert sizes[i,j] == p["distinct"]
        valid = []
        for mask in range(1 << (len(edges)-2)):
            cut = [0]+[i for i in range(1,len(edges)-1) if mask & (1 << (i-1))]+[len(edges)-1]
            spans = list(zip(cut,cut[1:]))
            if all(j == i+1 or sizes[i,j] <= cap for i,j in spans):
                valid.append((sum(sizes[i,j] for i,j in spans),len(spans)))
        assert min(valid) == (parts[0]["cost"],len(parts))
    assert dict(offsets) == {k:len(v) for k,v in raw.items()}


def check(run,expect_decline=False):
    logits,window=audit["inspect"](run)
    assert list(logits)==["root"]
    raw,counts=routes(run)
    cmd=(run/"command.sh").read_text()
    log=(run/"server.log").read_text(errors="replace")
    mode=re.search(r"INFERSSD_PAIRED_PREFILL=(\w+)",cmd)
    mode=mode.group(1) if mode else "wide"
    mic=re.search(r"INFERSSD_PAIR_ROWS=(\d+)",cmd)
    u=int(mic.group(1)) if mic else window["rows"]//2
    tail=window["rows"]%u
    if tail:
        assert "INFERSSD_PAIR_PARTIAL=1 " in cmd and tail>1 and mode in ("shared","serial")
    pieces=(window["rows"]+u-1)//u
    assert 2<=pieces<=8
    events=parse(log,"[ssd_pair]")
    joins=parse(log,"[ssd_pair_layer]")
    assert "[ssd_pair_audit] failed" not in log
    startup,main=log.split("| new prompt,")
    bootstrap=parse(startup,"[ssd_prefill_union]")
    union=parse(main,"[ssd_prefill_union]")
    probe=[(int(e["layer"]),int(e["rows"])) for e in bootstrap]
    assert counts[:len(probe)]==probe and all(n==1 for _,n in probe)
    # 启动探测也逐条校验，使用和原始日志对应的边界分离真实请求。
    for layer,n in probe:
        del raw[layer][:n]
    counts=counts[len(probe):]
    telemetry=[e for e in (json.loads(line) for line in (run/"telemetry.jsonl").read_text().splitlines())
               if e.get("ev")=="ssd.prefill.layer"]
    assert [(e["layer"],e["n_tokens"]) for e in telemetry]==probe+counts
    active=telemetry[len(probe):]
    logical=general["prefill_layers"](main)
    assert [(q["layer"],q["rows"]) for q in logical]==counts
    check_partitions(logical,raw)
    assert all(int(q["ranks"])==6 and int(q["live"])==int(q["rows"])*6 for q in union)
    flags=[e["event"] for e in events]
    if expect_decline:
        assert mode=="shared" and "INFERSSD_PAIR_FIRST=39 " in cmd
        assert flags==["decline"] and events[0]["reason"]=="join" and not joins,events
        assert "[ssd_pair] event=undo_failed" not in log
        assert counts[0]==(0,window["rows"]) and counts[-1]==(39,1)
        mode="fallback"
    if mode=="native":
        assert flags==["native"],events
    elif mode in ("shared","serial"):
        assert flags==["submit","finish"] and int(events[1]["status"])==0,events
        assert int(events[0]["paired"])==len(joins)>0 and int(events[0]["micro"])==u
        for j in joins:
            sizes=list(map(int,j["rows"].split(","))) if "rows" in j else [int(j["a"]),int(j["b"])]
            layer=int(j["layer"])
            assert 2<=len(sizes)<=pieces and int(j.get("pieces",2))==len(sizes)
            assert all(0<n<=u for n in sizes) and j["mode"]==mode
            if layer==0:
                assert sizes==[tail or u]+[u]*(pieces-1),sizes
            count=[n for l,n in counts if l==layer]
            assert count==([sum(sizes)] if mode=="shared" else sizes), (j,count)
    elif mode=="wide":
        assert not flags
    elif mode=="fallback":
        assert expect_decline and len(counts)==40
    else:
        raise AssertionError(mode)
    if mode=="native":
        assert [n for l,n in counts if l==0]==[u]*pieces
    assert len(raw[0])==window["rows"] and len(raw[39])>=1
    record=window["cases"]["root"]
    tm=logits["root"][1]
    info=dict(name=run.name,mode=mode,rows=window["rows"],micro=u,events=events,joins=joins,
              counts=counts,partitions=[q for q in logical if "segments" in q],
              bootstrap_records=len(probe),gpu_routes=sum(t["gpu_routes"] for t in active),
              request_read=sum(t["read_bytes"] for t in active),ttft=record["first_token_s"],wall=record["wall_s"],pp=tm["prompt_tps"],
              tg=tm["decode_tps"],slots=sum(len(v)*6 for v in raw.values()),
              unique_requests=sum(int(r["union"]) for r in union),resources=summary(run),
              route_sha=hashlib.sha256((run/"routes.bin").read_bytes()).hexdigest(),
              startup=float((run/"ready.time").read_text())-float((run/"launch.time").read_text()),
              total=float((run/"client-end.time").read_text())-float((run/"launch.time").read_text()))
    return raw,logits["root"],info


def compare(a,b):
    x,y=a[0],b[0]
    different={}
    shape=[]
    for layer in range(40):
        if len(x[layer])!=len(y[layer]):
            shape.append((layer,len(x[layer]),len(y[layer])))
            continue
        for i,name in enumerate(("input","ids","weights","output")):
            bad=[j for j,(r,s) in enumerate(zip(x[layer],y[layer])) if r[i]!=s[i]]
            if bad:
                different.setdefault(name,[]).append((layer,len(bad),bad[0]))
    return dict(shape=shape,diff=different,logits=audit["compare"](a[1],b[1]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exact",action="store_true")
    p.add_argument("--join-fallback",action="store_true",help="expect only the final run to decline before submission")
    args=p.parse_args()
    results=[check(run,args.join_fallback and i==len(args.runs)-1) for i,run in enumerate(args.runs)]
    comparisons=[compare(results[0],r) for r in results[1:]]
    out=dict(runs=[r[2] for r in results],comparisons=comparisons)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for x in out["runs"]:
        print(x["name"][-6:],x["mode"],x["slots"],x["unique_requests"],round(x["pp"],3),round(x["ttft"],2),
              x["resources"]["prefill_read_bytes"],x["resources"]["gpu_used_peak_mib"])
    for c in comparisons:
        print("shape_diff",c["shape"][:1],"first",{k:v[:1] for k,v in c["diff"].items()},
              "logits",c["logits"]["all_equal"],"top",c["logits"]["top_equal"],"ids",c["logits"]["ids_equal"])
    if args.exact and (not comparisons or any(c["shape"] or c["diff"] or not all(c["logits"][k] for k in
                        ["all_equal","top_equal","ids_equal"]) for c in comparisons)):
        raise SystemExit(3)
