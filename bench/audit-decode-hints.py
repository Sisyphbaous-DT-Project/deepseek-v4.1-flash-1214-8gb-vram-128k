#!/usr/bin/env python3
"""从解码候选和真实下一层集合验证两种排序，同一条轨迹上比较入选前八名的命中数。"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import runpy

traffic = runpy.run_path(str(Path(__file__).with_name("audit-traffic.py")))
parse = traffic["parse"]


def numbers(text):
    return list(map(int, text.split(",")))


def orders(ids, n):
    assert 1 <= n <= 42 and len(ids) == 6*n
    scores = {}
    for r in range(n):
        row = ids[r*6:r*6+6]
        assert len(set(row)) == 6 and min(row) >= 0 and max(row) < 384
    for k in range(6):
        for expert in ids[k::6]:
            scores[expert] = scores.get(expert,0) + Fraction(1,k+1)
    return list(scores)[:64], sorted(scores,key=lambda e:-scores[e])[:64]


def inspect(path):
    info = traffic["inspect"](path)
    assert info["depth"] == 8 and "INFERSSD_AUDIT_DECODE_HINTS=1 " in info["command"]
    fused = "INFERSSD_HINT_CONSENSUS=1 " in info["command"]
    assert fused or "INFERSSD_HINT_CONSENSUS=0 " in info["command"]
    log = (path/"server.log").read_text(errors="replace")
    hints = parse(log,"[ssd_decode_hint]")
    layers = [r for r in map(json.loads,(path/"telemetry.jsonl").open()) if
              r["ev"]=="ssd.place.layer" and r["decode"] and r["layer"]>0]
    assert len(hints) == len(layers) == 39*info["passes"]
    counts = Counter()
    by_layer = [Counter() for _ in range(40)]
    for hint, layer in zip(hints,layers,strict=True):
        il = layer["layer"]
        n = layer.get("rows",1)
        assert int(hint["target"]) == il and int(hint["rows"]) == n
        original, consensus = orders(numbers(hint["ids"]),n)
        assert int(hint["fused"]) == int(fused and n>1)
        assert numbers(hint["merged"]) == (consensus if fused else original)
        selected = set(layer["selected_experts"])
        d = {}
        for depth in (2,4,8,16):
            a = set(original[:depth])
            b = set(consensus[:depth])
            assert len(a)==len(b)
            left, right = len(a & selected), len(b & selected)
            d.update({f"possible_{depth}":len(a),f"rank_{depth}":left,f"sum_{depth}":right,
                      f"wins_{depth}":int(right>left),f"losses_{depth}":int(right<left)})
        d.update(layers=1,multirow=int(n>1),changed=int(original!=consensus))
        counts.update(d)
        by_layer[il].update(d)
    assert counts["multirow"] > 0
    return dict(info,consensus=fused,order_counts=dict(counts),order_by_layer=[dict(v) for v in by_layer])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path,nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    rows=[inspect(d) for d in a.runs]
    assert len({tuple(r["source_hashes"]) for r in rows})==1
    for task in sorted({r["task"] for r in rows}):
        pair=[(p,r) for p,r in zip(a.runs,rows,strict=True) if r["task"]==task]
        assert len(pair)==2 and {r["consensus"] for p,r in pair}=={False, True}
        assert len({r["input_digest"] for p,r in pair})==1
        assert len({(p/"settings.ssd").read_bytes() for p,r in pair})==1
        assert len({r["command"].replace(r["attempt"],"RUN").replace("INFERSSD_HINT_CONSENSUS=1 ",
                    "INFERSSD_HINT_CONSENSUS=0 ") for p,r in pair})==1
    with a.out.open("x") as f:
        json.dump(rows,f,indent=2)
        f.write("\n")
    for r in rows:
        data=r["order_counts"]
        print(r["attempt"][-6:],r["task"],r["consensus"],data["layers"],data["rank_8"],data["sum_8"],
              data["possible_8"],r["prefetch_useful"],r["prefetch_issued"],round(r["predicted_per_second"],3),
              round(r["decode_total_read_bytes"]/1e9/r["predicted_n"],5),r["output_digest"][:8])
