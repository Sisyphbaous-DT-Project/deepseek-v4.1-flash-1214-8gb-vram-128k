"""比较单槽数值请求各步完整词表，以及保存、恢复后的续接。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from struct import unpack

p04 = runpy.run_path(str(Path(__file__).with_name("audit-p04.py")))
read_case = p04["read_case"]


def inspect(run):
    path = run / "multiturn"
    meta = json.loads((path / "window.json").read_bytes())
    assert not (run / "watchdog.log").read_text().strip()
    assert not (run / "gpu-sampler.log").read_text().strip()
    assert int((run/"resources.tsv").read_text().splitlines()[-1].split()[0]) >= int(float((run/"client-end.time").read_text()))
    records = {}
    with (run / "logits.f32").open("rb") as f:
        for key, case in meta["cases"].items():
            data = read_case(path / key)
            assert data["tokens"] == case["tokens"]
            assert data["probabilities"]
            logits = []
            for i, token in enumerate(data["tokens"]):
                header = f.read(12)
                slot, pos, n = unpack("<iii",header)
                assert (slot,pos) == (0,i) and 128822 < n < 1000000, (slot,pos,n,key,i)
                buf = f.read(n*4)
                values = memoryview(buf).cast("f")
                assert len(values) == n and all(math.isfinite(v) for v in values)
                assert token == max(range(n), key=values.__getitem__), (token, key, i)
                logits.append(buf)
            records[key] = (logits,data)
        assert not f.read(1)
    return records,meta


def compare(a,b):
    x, ax = a
    y, by = b
    assert len(x) == len(y) and ax["request"] == dict(by["request"],cache_prompt=ax["request"]["cache_prompt"])
    rows = []
    for i,(u,v) in enumerate(zip(x,y)):
        assert len(u) == len(v)
        row = dict(i=i,vocab=len(u)//4,exact=u==v,sha256_a=hashlib.sha256(u).hexdigest(),
                   sha256_b=hashlib.sha256(v).hexdigest())
        if u != v:
            xx,yy = memoryview(u),memoryview(v)
            row["different_bits_count_values"] = sum(a != b for a,b in zip(xx.cast("I"),yy.cast("I")))
            diff = [abs(a-b) for a,b in zip(xx.cast("f"),yy.cast("f"))]
            row.update(max_abs=max(diff),mean_abs=sum(diff)/len(diff))
        rows.append(row)
    return dict(ids_equal=ax["tokens"] == by["tokens"],top_equal=ax["probabilities"] == by["probabilities"],
                all_equal=all(r["exact"] for r in rows),rows=rows)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    items=[inspect(p) for p in args.runs]
    meta=[]
    for p,(_,m) in zip(args.runs,items):
        cli=(p/"command.sh").read_text().replace(p.name,"<RUN>")
        meta.append(dict(name=p.name,window=m,resources=p04["summary"](p),
                         startup_s=float((p/"ready.time").read_text())-float((p/"launch.time").read_text()),
                         total_s=float((p/"client-end.time").read_text())-float((p/"launch.time").read_text()),
                         binary=(p/"hashes.txt").read_text().splitlines()[0].split()[0],
                         command=hashlib.sha256(cli.encode()).hexdigest(),
                         settings=hashlib.sha256((p/"settings.ssd").read_bytes()).hexdigest()))
    results={}
    for i,(records,m) in enumerate(items):
        if i:
            for name in sorted(records.keys() & items[0][0].keys()):
                results[f"0-{i}:{name}"]=compare(items[0][0][name],records[name])
        if "reopen" in records:
            j,=[k for k,x in enumerate(meta) if x["name"]==m["ref"] and k<i]
            base=meta[j]["window"]
            assert base["slot_sha256"]==m["slot_sha256"] and base["rows"]==m["rows"]
            assert m["actions"]["restore"]["n_restored"]==m["actions"]["save"]["n_saved"]==base["rows"]
            assert m["actions"]["restore"]["n_read"]==base["actions"]["save"]["n_written"]
            assert m["bytes_equal"]==(m["slot_sha256"]==m["roundtrip_sha256"])
            assert records["reopen"][1]["cache"]==base["rows"]
            diff=compare(items[j][0]["warm"],records["reopen"])
            diff["bytes_equal"]=m["bytes_equal"]
            for attr in ("command","binary","settings"):
                diff[attr+"_equal"]=meta[j][attr]==meta[i][attr]
            results[f"{j}-{i}:warm-reopen"]=diff
        if "restored" in records:
            assert m["actions"]["save"]["n_saved"] == m["actions"]["restore"]["n_restored"] == m["rows"]
            state = args.runs[i]/"slots"/"prefix.bin"
            if state.exists():
                with state.open("rb") as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest() == m["slot_sha256"]
            for name in ("restored","cold"):
                results[f"{i}:warm-{name}"]=compare(records["warm"],records[name])
    assert results
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(dict(inputs=meta,comparisons=results),f,ensure_ascii=False,indent=2)
        f.write("\n")
    for key,r in results.items():
        print(key,"ID",r["ids_equal"],"top",r["top_equal"],"all",r["all_equal"],
              "floats",sum(x["vocab"] for x in r["rows"]),"max",max(x.get("max_abs",0) for x in r["rows"]))
