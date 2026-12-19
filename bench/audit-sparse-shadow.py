#!/usr/bin/env python3
"""在同一张图、相同查询及完整历史上逐层核对稀疏取行结果。"""
import argparse
import json
from pathlib import Path
import runpy

real = runpy.run_path(str(Path(__file__).resolve().with_name("audit-real-1214.py")))
parse = real["audit"]["parse_rows"]


def inspect(path):
    row = real["examine"](path)
    assert "INFERSSD_VERIFY_SPARSE_ROWS=1 " in row["command"] and "GGML_FA_SPARSE_IDX=1 " in row["command"]
    log = (path/"server.log").read_text(errors="surrogateescape").split("| new prompt,")[-1]
    graphs = []
    for line in log.splitlines():
        if "[ssd_fa_graph]" in line:
            meta, = parse(line, "[ssd_fa_graph]")
            graphs.append(dict(meta={k:int(v) for k,v in meta.items()},layers=[]))
        if "[ssd_fa_compare]" in line:
            event, = parse(line, "[ssd_fa_compare]")
            graphs[-1]["layers"].append(dict(layer=int(event["name"].removeprefix("kv_compare-")),
                count=int(event["count"]), different=int(event["different"]),
                nonfinite=int(event["nonfinite"]), max_abs=float(event["max_abs"])))
    first = len(row["groups"])
    assert [g["meta"]["rows"] for g in graphs[:first]] == row["groups"]
    assert all(g["meta"]["packed"] == 0 and not g["layers"] for g in graphs[:first])
    assert len(graphs)>first
    for g in graphs[first:]:
        a = g["meta"]
        assert a["dense"] == a["range"] == 0 and a["sparse"] == 40+a["packed"]
        assert a["cpu"]+a["gpu"] == a["sparse"] and a["other"] == 0
        assert len(g["layers"]) == a["packed"] == 38 and a["split"] == 8
        assert sorted(k["layer"] for k in g["layers"]) == list(range(2,40))
        assert all(l["count"] == 512*64*a["rows"] for l in g["layers"])
    rows = [x for g in graphs for x in g["layers"]]
    row.update(graphs=graphs, comparisons=len(rows), floats=sum(x["count"] for x in rows),
               unequal=sum(x["different"] for x in rows), nonfinite=sum(x["nonfinite"] for x in rows),
               max_abs=max(x["max_abs"] for x in rows))
    return row

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("runs",type=Path,nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    opts=cli.parse_args()
    data=[inspect(path) for path in opts.runs]
    for row in data:
        print(row["run"][-6:],row["arm"],row["correct"],row["comparisons"],row["floats"],
              row["unequal"],row["nonfinite"],row["max_abs"])
    with opts.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False)
        f.write("\n")
    assert all(not r["unequal"] and not r["nonfinite"] and r["max_abs"]==0 for r in data)
