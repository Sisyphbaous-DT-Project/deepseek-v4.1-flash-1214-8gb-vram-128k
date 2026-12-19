#!/usr/bin/env python3
"""固定已执行的 GPU 命中与访问顺序，复算逐专家页读量，并估计离线最少未命中次数。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

traffic=runpy.run_path(str(Path(__file__).with_name("audit-traffic.py")))
BLOCK=4096


def geometry(facts):
    tensors={t['name']:t for t in facts["tensors"]}
    def role(layer,part):
        t=tensors[f"blk.{layer}.ffn_{part}_exps.weight"]
        width,rem=divmod(t["bytes"],384)
        assert not rem and t["shape"][-1]==384
        return [(((t["offset"]+i*width)%BLOCK+width+BLOCK-1)//BLOCK)*BLOCK for i in range(384)]
    sizes=[]
    strides=[]
    for il in range(40):
        roles=[role(il,s) for s in ("gate","up","down")]
        sizes.append(list(map(sum, zip(*roles))))
        strides.append(sum(map(max,roles)))
    return sizes,strides

def offline(series, cap, sizes, initial):
    # 整块开始时同时请求一组唯一专家，计算后允许丢弃刚来的行，不强制插入。
    # 同成本下保留下一次最早需要的 cap 个。字节不同，分别给出可行读量和计数下界。
    after=[None]*len(series)
    upcoming={}
    for i in range(len(series)-1,-1,-1):
        after[i]={e:upcoming.get(e,len(series)) for e in series[i]}
        for e in series[i]:
            upcoming[e]=i
    first=sorted((t,e) for e,t in upcoming.items() if e in initial)
    held={e:t for t,e in first[:cap]}
    missed=volume=0
    for i,ids in enumerate(series):
        for e in ids:
            if e in held:
                assert held[e]==i
            else:
                missed+=1
                volume+=sizes[e]
        held.update(after[i])
        if len(held)>cap:
            held={e:held[e] for e in sorted(held,key=lambda e:(held[e],e))[:cap]}
    return (missed, volume, missed*min(sizes))


def evaluate(series, quotas, sizes, initial):
    layers=[offline(blocks,cap,bs,seed) for blocks,cap,bs,seed in zip(series,quotas,sizes,initial,strict=True)]
    misses,read,minimum=map(sum,zip(*layers))
    return dict(misses=misses, feasible_bytes=read, minimum_bytes=minimum, misses_by_layer=[l[0] for l in layers])


def allocate(budget, strides):
    # 本机 uniform 的层顺序为 0..39，未把完整的某一模型层固定到 GPU。
    cap=[0]*40
    for _ in range(384):
        for i,cost in enumerate(strides):
            if budget < cost:
                return cap,budget
            cap[i]+=1
            budget-=cost
    return cap,budget

def inspect(d,sizes,strides):
    item=traffic["inspect"](d)
    # 只核对固定额度、无收缩的样本。部署压力事件另看实测。
    cache=item["cache"]
    assert not cache["shrink_ops"] and cache["capacity_bytes"]==cache["enabled_bytes"]
    quotas,slack=allocate(cache["budget_bytes"],strides)
    if cache["budget_bytes"]-slack!=cache["capacity_bytes"]:
        raise ValueError((d,quotas,slack,cache))
    original=[set() for _ in range(40)]
    need=[[] for _ in range(40)]
    pp=False
    logical=read=already=0
    gain_by_pass=[]
    for s in (d/"telemetry.jsonl").open():
        r=json.loads(s)
        if r["ev"]=="ssd.prefill.graph":
            pp=True
        if r["ev"]!="ssd.place.layer":
            continue
        layer=r["layer"]
        if not r["decode"]:
            if pp:
                original[layer].update(r["selected_experts"])
            continue
        residual=[(e,hit) for e,gpu,hit in zip(r["selected_experts"],r["vram_hit"],r["cache_hit"],strict=True) if not gpu]
        need[layer].append([e for e,_ in residual])
        weight=sum(sizes[layer][e] for e,hit in residual if not hit)
        assert weight==r["read_bytes"], (d,r["token"],layer,weight,r["read_bytes"])
        read+=weight
        logical+=sum(sizes[layer][e] for e,hit in residual)
        already+=sum(sizes[layer][e] for e,hit in residual if hit)
        if layer==0:
            gain_by_pass.append(0)
        gain_by_pass[-1]+=weight
    assert logical==already+read and read==item["decode_read_bytes"]
    assert all(len(rows)==item["passes"] for rows in need)
    free=[set(range(384)) for _ in range(40)]
    cold=evaluate(need,quotas,sizes,[()]*40)
    prior=evaluate(need,quotas,sizes,original)
    optimal=evaluate(need,quotas,sizes,free)
    # 预算档只作离线敏感性分析，沿用既有 GPU 放置和访问顺序。
    variants={}
    for mib in [8192,11264,13312]:
        cap,_=allocate(mib<<20,strides)
        best=evaluate(need,cap,sizes,original)
        variants[str(mib)]=dict(slots=sum(cap),minimum=best["minimum_bytes"],feasible=best["feasible_bytes"])
    return dict(name=d.name,task=item["task"],tokens=item["predicted_n"],cache=cache,quota=quotas,
                decode_expert_calls=sum(map(len,need)),non_vram_bytes=logical,ram_hit_bytes=already,
                read=read,prefetch=item["prefetch_reader_bytes"],actual=item["decode_total_read_bytes"],
                per_pass_demand=gain_by_pass,unique_pp_by_layer=[len(v) for v in original],
                cold=cold,preloaded=prior,all_free=optimal,by_budget=variants)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path,nargs="+")
    cli.add_argument("--facts",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    assert len(set(p.resolve() for p in args.runs))==len(args.runs)
    facts=json.loads(args.facts.read_bytes())
    assert facts["architecture"]=="deepseek41" and len(facts["files"])==5
    sizes,strides=geometry(facts)
    records=[inspect(p,sizes,strides) for p in args.runs]
    result=dict(geometry=sha256(json.dumps(sizes).encode()).hexdigest(),strides=strides,data=records)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    for x in records:
        n=x["tokens"]*1e9
        print(x["name"][-6:],x["tokens"],sum(x["quota"]),
              *[round(x[k]/n,4) for k in ("actual","read","prefetch")],
              *[round(x[k]["feasible_bytes"]/n,4) for k in ("cold","preloaded","all_free")],
              round(x["by_budget"]["13312"]["feasible"]/n,4))
