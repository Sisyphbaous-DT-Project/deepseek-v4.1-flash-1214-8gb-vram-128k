#!/usr/bin/env python3
"""固定历史 VRAM 选择，测量不同主存淘汰规则的冷起始敏感性。无预取、无跨请求复用。"""
from collections import Counter
from pathlib import Path
from statistics import mean
import argparse, json

# 配置选择只读早期题。第二组只报告跨题误差。
TRAIN = ("Bn8ned","O2i6tT","dsGRA6","Sabdqq","ZDEoVr")
TEST = ("8SRZnr","Pp0CWL","shwgd4","rmBZ3w","TmvLop","FGZT39")
N = 40

def trace(directory):
    layers = [[] for _ in range(N)]
    rows = 0
    for line in (directory/"telemetry.jsonl").open():
        d = json.loads(line)
        if d["ev"] != "ssd.place.layer" or not d["decode"]:
            continue
        assert d["success"] and d["layer"] == rows % N
        ids = d["selected_experts"]
        assert len(set(ids)) == len(ids) == len(d["vram_hit"])
        layers[d["layer"]].append([e for e,v in zip(ids,d["vram_hit"]) if not v])
        rows += 1
    assert rows >= N and rows % N == 0
    return layers

def misses(series, cap, half):
    # 在整次访问结束后选下一块的驻留集合。发起请求时按已有集合统计，无未来信息。
    score, live, total = {}, set(), 0
    decay = 2**(-1/half)
    for step, ids in enumerate(series):
        total += sum(e not in live for e in ids)
        for e in ids:
            old, when = score.get(e,(0.,step))
            score[e] = (old * decay**(step-when)+1.,step)
        current = live.union(ids)
        if len(current) <= cap:
            live = current
            continue
        def key(e):
            hot, last = score[e]
            return hot*decay**(step-last), last, -e
        live = set(sorted(current, key=key, reverse=True)[:cap])
    return total

def model(name, traces):
    # 40 层均约 39 槽。这里只比较同槽数的改动，按访问个数报告，不折算字节或时间。
    def run(count, half):
        return [misses(layer, count, half) for layer in traces]
    values = {str(half):sum(run(39,half)) for half in (1,2,4,8,16,32,64)}
    base = run(39,16)
    side = {str(cap):run(cap,16) for cap in (27,33,39,45,51,63)}
    return dict(name=name, visits=len(traces[0]), residual=sum(len(r) for l in traces for r in l),
                misses=values, layers=base, side=side)

def group(row, cap, g):
    return sum(row["side"][str(cap)][5*g:5*g+5])

def choose(rows):
    from itertools import product
    costs = {(g,c):mean(group(r,c,g)/sum(r["layers"]) for r in rows) for g in range(8) for c in (27,33,39,45,51)}
    configs = (p for p in product((27,33,39,45,51),repeat=8) if sum(p)==312)
    return min(configs,key=lambda p:sum(costs[k,c] for k,c in enumerate(p)))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train",type=Path,nargs="+",help="历史运行目录，按此组选择缓存参数")
    p.add_argument("--test",type=Path,nargs="+",help="独立留出运行目录")
    args=p.parse_args()
    if bool(args.train)!=bool(args.test):
        p.error("--train 和 --test 需同时提供")
    if args.train and len({d.resolve() for d in args.train+args.test})!=len(args.train)+len(args.test):
        p.error("训练和留出目录不可重复")
    root=Path(__file__).resolve().parent
    def data(paths,names):
        if paths is None:
            paths=[next(root.glob("spec-*"+s)) for s in names]
        return [model(d.name,trace(d)) for d in paths]
    train=data(args.train,TRAIN)
    allocation=choose(train)
    best=min((1,2,4,8,16,32,64),key=lambda h:mean(r["misses"][str(h)]/r["misses"]["16"] for r in train))
    print("by five layers",allocation,"half-life",best)
    test=data(args.test,TEST)
    for r in train+test:
        size=sum(r["layers"])
        r["tuned"]=sum(group(r,c,i) for i,c in enumerate(allocation))
        print(r["name"][-6:], r["visits"], [round(100*(n/size-1),1) for n in r["misses"].values()],
              round(100*(r["tuned"]/size-1),1))
    with args.out.open("x") as dst:
        json.dump(dict(train=train, test=test, half=best, allocation=allocation),dst,indent=2)
        dst.write("\n")
