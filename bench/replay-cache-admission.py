"""按已经到达的 CPU 专家集合模拟准入顺序和衰减尺度，显存命中沿用实机，主存按空起步。"""
import argparse
from pathlib import Path
import json
import runpy
from statistics import mean

limits=runpy.run_path(str(Path(__file__).with_name("audit-cache-limit.py")))


def sequence(d):
    rows=[[] for _ in range(40)]
    for line in (d/"telemetry.jsonl").open():
        t=json.loads(line)
        if t["ev"]=="ssd.place.layer" and t["decode"]:
            ids=[e for e,v in zip(t["selected_experts"],t["vram_hit"],strict=True) if not v]
            assert len(ids)==len(set(ids)) and t["success"]
            rows[t["layer"]].append(ids)
    assert len({len(x) for x in rows})==1 and rows[0]
    return rows


def replay(blocks, cap, sizes, rank, half, horizon):
    # 一次请求中的各行全部在准入之前已知。当前命中不会被同次其他请求驱逐。
    heat={}
    live={}
    misses=read=clock=0
    for ids in blocks:
        age=2**(-len(ids)/(cap*half) if horizon else -1/half)
        for k in heat: heat[k]*=age
        for k in ids: heat[k]=heat.get(k,0.)+1
        candidates=[]
        pinned=set(ids)
        for k in ids:
            if k in live:
                clock+=1
                live[k]=clock
            else:
                misses+=1
                read+=sizes[k]
                candidates.append(k)
        victims=sorted((k for k in live if k not in pinned),key=lambda k:(heat[k],live[k]),reverse=True)
        if rank:
            candidates.sort(key=lambda k:-heat[k])
        for k in candidates:
            if len(live)==cap:
                if not victims: break
                if heat[k]<heat[victims[-1]]: continue
                del live[victims.pop()]
            clock+=1
            live[k]=clock
    return misses,read


def run(path,geometry,capacity):
    sizes,strides=geometry
    caps,_=limits["allocate"](capacity<<20,strides)
    batches=sequence(path)
    t=json.loads((path/"spec-score.json").read_bytes())
    modes=[("arrival",False,16,False),("ranked",True,16,False)]
    modes.extend((f"steps-{n}",True,n,False) for n in (1,2,4,8,32,64))
    modes.extend((f"volume-{n}",True,n,True) for n in (.5,1,2,4,8))
    results={}
    for name,ranked,scale,volume in modes:
        layers=[replay(b,c,s,ranked,scale,volume) for b,c,s in zip(batches,caps,sizes,strict=True)]
        results[name]=dict(misses=sum(l[0] for l in layers),read=sum(l[1] for l in layers))
    first=results["arrival"]["read"]
    return dict(run=path.name,task=t["task"],n=t["engine"]["predicted_n"],measurements=results,
                relative={name:d["read"]/first for name,d in results.items()})


def summarize(rows):
    return {k:mean(r["relative"][k] for r in rows) for k in rows[0]["relative"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--facts",type=Path,required=True)
    cli.add_argument("--train",nargs="+",type=Path,required=True)
    cli.add_argument("--test",nargs="+",type=Path,required=True)
    cli.add_argument("--mib",type=int,default=11264)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    assert len(set(d.resolve() for d in a.train+a.test))==len(a.train+a.test)
    assert a.mib>=512
    sizes=limits["geometry"](json.loads(a.facts.read_bytes()))
    train=[run(p,sizes,a.mib) for p in a.train]
    a1=summarize(train)
    choice=min(a1,key=a1.get)
    test=[run(p,sizes,a.mib) for p in a.test]
    a2=summarize(test)
    with a.out.open("x") as f:
        json.dump(dict(mib=a.mib,train=train,selected=choice,train_ratio=a1,test=test,test_ratio=a2),f,indent=2)
        f.write("\n")
    print(choice)
    for k in a1:
        print(k,round(a1[k],5),round(a2[k],5))
    for r in test:
        print(r["run"][-6:],r["task"],round((r["relative"][choice]-1)*100,2))
