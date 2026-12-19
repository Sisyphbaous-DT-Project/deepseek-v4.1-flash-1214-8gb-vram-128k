#!/usr/bin/env python3
"""按专家三份张量的物理页核对按需读量。比较同一输入及输出下各次生成的专家集合。"""
import argparse
import json
from pathlib import Path
import runpy

base = Path(__file__).resolve().parent
geometry = runpy.run_path(str(base/"audit-cache-limit.py"))["geometry"]


def collect(path, sizes):
    calls = []
    for line in (path/"telemetry.jsonl").open():
        row = json.loads(line)
        if row["ev"] != "ssd.place.layer" or not row["decode"]:
            continue
        i = row["layer"]
        assert i == len(calls)%40 and row["success"]
        ids = row["selected_experts"]
        active = set(ids)
        hot, cached = [{e for e,hit in zip(ids,row[field],strict=True) if hit}
                       for field in ("vram_hit","cache_hit")]
        assert len(active)==len(ids) and not (hot & cached)
        assert all(0 <= e < len(sizes[i]) for e in active)
        chosen, on_gpu, in_ram = [sum(sizes[i][e] for e in part) for part in (active, hot, cached)]
        demand = chosen - on_gpu - in_ram
        assert demand == row["read_bytes"], (path.name, len(calls), demand, row["read_bytes"])
        # cpu-sink.cpp 仅在多行生成时记录 rows。单行应恰好有 6 个不同的专家。
        n = row.get("rows", 1)
        assert 6 <= len(active) <= 6*n
        calls.append((active, hot, cached, chosen, on_gpu, in_ram, n))
    assert calls and len(calls)%40==0
    return calls


def compare(row, ref, calls):
    totals = [sum(len(x[i]) for x in calls) for i in range(3)]
    selected, gpu, ram = [sum(x[i] for x in calls) for i in range(3,6)]
    assert selected-gpu-ram == row["decode_read_bytes"]
    assert totals == [row["unique_requests"],row["decode_vram_hits"],row["unique_ram_hits"]]
    assert [x[6] for x in ref] == [x[6] for x in calls]
    changes = {}
    for i,key in enumerate(("selected", "vram", "ram")):
        diff = [j for j,(x,y) in enumerate(zip(ref,calls,strict=True)) if x[i]!=y[i]]
        xor = sum(len(x[i]^y[i]) for x,y in zip(ref,calls,strict=True))
        changes[key] = dict(count=len(diff), different_slots=xor,
                            first_pass_layer=divmod(diff[0],40) if diff else None)
    return dict(run=row["attempt"], layers=len(calls), unique=totals[0], vram=totals[1], ram=totals[2],
                selected_bytes=selected, vram_bytes=gpu, ram_bytes=ram, demand_bytes=selected-gpu-ram,
                difference=changes)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path, help="audit-traffic.py --matrix 的输出")
    cli.add_argument("runs", type=Path, help="原始运行的上级目录")
    cli.add_argument("--facts", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    a=cli.parse_args()
    rows=json.loads(a.matrix.read_bytes())
    assert len(rows)==16 and len({r["matrix_signature"] for r in rows})==1
    assert len({r["output_digest"] for r in rows})==1
    sizes,_=geometry(json.loads(a.facts.read_bytes()))
    reference,=[r for r in rows if r["cache"]["budget_bytes"]==0 and r["depth"]==0]
    ref=collect(a.runs/reference["attempt"],sizes)
    result=[]
    for row in rows:
        data=compare(row,ref,collect(a.runs/row["attempt"],sizes))
        result.append(data)
        print(data["run"][-6:],data["unique"],data["vram"],data["ram"],data["difference"]["selected"]["count"])
    with a.out.open("x") as f:
        json.dump(dict(reference=reference["attempt"],runs=result),f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
