"""逐步对照两个单序列预填实验的解码选中专家、物理层级和全部词表分数。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

check=runpy.run_path(str(Path(__file__).with_name("audit-logits.py")))


def trace(path):
    records,meta=check["inspect"](path)
    steps,details=records["root"]
    assert len(records)==1
    rows=[]
    with (path/"telemetry.jsonl").open() as f:
        for event in map(json.loads,f):
            if event["ev"]!="ssd.place.layer" or not event["decode"]:
                continue
            # ssd.place.layer 只为多行投机验证写入 rows。这里按单行逐层对齐。
            assert event["success"] and event.get("rows",1)==1
            layer=event["layer"]
            assert layer==len(rows)%40 and event["token"]==meta["rows"]+len(rows)//40
            ids=event["selected_experts"]
            assert len(ids)==len(set(ids))==6
            gpu=event["vram_hit"]
            ram=event["cache_hit"]
            assert event["vram_hits"]==sum(gpu) and event["cache_hits"]==sum(ram)
            assert not any(g and h for g,h in zip(gpu,ram,strict=True))
            assert event["cache_misses"]==len(ids)-sum(gpu)-sum(ram)
            rows.append((ids,gpu,ram))
    assert len(rows)==40*(len(steps)-1)
    launch=dict(command=(path/"command.sh").read_text().strip(),
                hashes=(path/"hashes.txt").read_text().splitlines(),
                settings=sha256((path/"settings.ssd").read_bytes()).hexdigest(),
                profile=(path/"profile.txt").read_text().strip(),
                size=meta["rows"])
    return (steps,details), rows, launch


def examine(a,b):
    (left,x,u),(right,y,v)=trace(a),trace(b)
    assert len(x)==len(y) and u["size"]==v["size"]
    assert u["settings"]==v["settings"] and u["profile"]==v["profile"] and u["hashes"]==v["hashes"]
    logits=check["compare"](left,right)
    for step,row in enumerate(logits["rows"]):
        row.update(routes=[],vram=[],ram=[],moved=[])
        if not step:
            continue
        for layer in range(40):
            i=(step-1)*40+layer
            if x[i][0]!=y[i][0]:
                row["routes"].append(layer)
                continue
            if x[i][1]!=y[i][1]:
                row["vram"].append(layer)
                row["moved"].extend([layer,e,g,h] for e,g,h in zip(x[i][0],x[i][1],y[i][1]) if g!=h)
            if x[i][2]!=y[i][2]:
                row["ram"].append(layer)
    return dict(runs=[a.name,b.name],launch=[u,v],comparison=logits)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert len(a.pairs)%2==0 and len(set(x.resolve() for x in a.pairs))==len(a.pairs)
    results=[examine(x,y) for x,y in zip(a.pairs[::2],a.pairs[1::2])]
    with a.out.open("x") as f:
        json.dump(results,f,indent=2,ensure_ascii=False)
        f.write("\n")
    for d in results:
        print(d["launch"][0]["size"],[(z["i"],z["exact"],len(z["routes"]),len(z["vram"]),len(z["ram"]))
                                       for z in d["comparison"]["rows"]])
