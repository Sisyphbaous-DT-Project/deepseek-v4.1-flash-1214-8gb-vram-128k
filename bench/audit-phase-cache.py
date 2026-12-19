"""从当前请求预填开始，对每层去重后仍需读盘的专家标记上一访问位置。"""
import argparse
import json
from pathlib import Path
import runpy

traffic=runpy.run_path(str(Path(__file__).with_name("audit-traffic.py")))


def inspect(directory,sizes=None):
    result=traffic["inspect"](directory)
    label=("new","prefill_direct","prefill_cached","decode_again")
    stats={k:dict(misses=0,first_two=0,estimate=0.0) for k in label}
    last, prior,layer_rows = {}, {}, []
    recent=recent_bytes=was_gpu=was_gpu_bytes=0
    gpu=set()
    active=False
    for line in (directory/"telemetry.jsonl").open():
        e=json.loads(line)
        if e["ev"]=="ssd.prefill.graph":
            active=True
        if not active or e["ev"]!="ssd.place.layer":
            continue
        il=e["layer"]
        rows=list(zip(e["selected_experts"],e["vram_hit"],e["cache_hit"]))
        if not e["decode"]:
            assert not layer_rows
            for expert,v,h in rows:
                prior[il,expert] = "prefill_cached" if v or h else "prefill_direct"
            continue
        step=len(layer_rows)//40
        assert il==len(layer_rows)%40
        demand=e["cache_misses"]
        # 有模型事实时按三角色的物理页精确计量。旧归档可继续按层内缺失数估算。
        average=e["read_bytes"]/demand if demand else 0
        measured=0
        origin={k:0 for k in label}
        for expert,v,h in rows:
            key=(il,expert)
            if v:
                gpu.add(key)
            if not (v or h):
                source="decode_again" if key in last else prior.get(key,"new")
                cur=stats[source]
                cur["misses"]+=1
                cur["first_two"]+=step<2
                volume=sizes[il][expert] if sizes else average
                cur["estimate"]+=volume
                if sizes:
                    cur["bytes"]=cur.get("bytes",0)+volume
                measured+=volume
                origin[source]+=1
                if key in last and step-last[key]<=4:
                    recent+=1
                    recent_bytes+=volume
                if key in gpu:
                    was_gpu+=1
                    was_gpu_bytes+=volume
            last[key]=step
        assert sum(origin.values())==demand
        if sizes:assert measured==e['read_bytes'],(step,il,measured,e['read_bytes'])
        layer_rows.append(origin)
    assert len(layer_rows)==result["decode_events"]
    assert sum(v["misses"] for v in stats.values())==result["unique_misses"]
    assert abs(sum(v["estimate"] for v in stats.values())-result["decode_read_bytes"]) < 1
    row=dict(run=directory.name,unique_prefill=len(prior),unique_decode=len(last),
                source=stats,original_demand=result["decode_read_bytes"],passes=result["passes"],
                prefetch=result["prefetch_reader_bytes"],generated=result["predicted_n"],
                recent=recent,recent_estimate=recent_bytes,ever_vram=was_gpu,ever_vram_estimate=was_gpu_bytes)
    if sizes:
        for value in stats.values():value.setdefault('bytes',0)
        row.update(accounting='layout-4096',recent_bytes=recent_bytes,ever_vram_bytes=was_gpu_bytes)
    return row


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",nargs="+",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--facts",type=Path,help="传入 --ssd-model-facts 的 JSON，核对每一层的实际字节")
    args=ap.parse_args()
    sizes=None
    if args.facts:
        geometry=runpy.run_path(str(Path(__file__).with_name("audit-cache-limit.py")))["geometry"]
        sizes,_=geometry(json.loads(args.facts.read_bytes()))
    data=[inspect(p,sizes) for p in args.runs]
    with args.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for x in data:
        print(x["run"][-6:],x["passes"],[(k,v["misses"],v["first_two"],round(v["estimate"]/1e9,3)) for k,v in x["source"].items()],
              x["recent"],x["ever_vram"])
