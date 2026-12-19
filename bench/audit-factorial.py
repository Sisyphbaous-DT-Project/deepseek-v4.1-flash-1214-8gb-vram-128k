#!/usr/bin/env python3
"""按实际执行顺序还原 A/B/C 全组合，分离完整数值对照与计时组。"""
from pathlib import Path
import argparse, hashlib, itertools, json, math, re, runpy, struct
from statistics import mean

BASE = Path(__file__).resolve().parent
attn = runpy.run_path(str(BASE/"audit-attn.py"))
paired = runpy.run_path(str(BASE/"audit-paired.py"))
parse = paired["parse"]


def record(d, r):
    log = (d/"server.log").read_text(errors="replace")
    start, main = log.split("| new prompt,")
    raw, sizes = paired["routes"](d)
    probes = [(int(a["layer"]),int(a["rows"])) for a in parse(start,"[ssd_prefill_union]")]
    live = [(int(a["layer"]),int(a["rows"])) for a in parse(main,"[ssd_prefill_union]")]
    assert all(c == 1 for _,c in probes) and sizes == probes+live
    for il,c in probes:
        del raw[il][:c]
    assert sum(len(layer)*6 for layer in raw.values()) == r["slot_rows"]
    hashes = []
    for il in range(40):
        # 按物理层和行号统一之后，切片方式不会改变两个摘要及 Top-6 的字节顺序。
        layers = raw[il]
        hashes.append(dict(rows=len(layers), before=digest(x[0] for x in layers),
            ids=digest(x[1] for x in layers), weights=digest(x[2] for x in layers),
            after=digest(x[3] for x in layers)))
    score = json.loads((d/"spec-score.json").read_bytes())
    logits = []
    with (d/"logits.f32").open("rb") as file:
        for i, token in enumerate(score["token_ids"]):
            slot, pos, vocab = struct.unpack("<3i", file.read(12))
            assert (slot,pos,vocab) == (0,i,129280)
            data = file.read(4*vocab)
            values = memoryview(data).cast("f")
            assert len(values)==vocab and all(math.isfinite(x) for x in values)
            assert token == max(range(vocab), key=values.__getitem__)
            logits.append(hashlib.sha256(data).hexdigest())
        assert not file.read(1)
    assert len(logits) == r["predicted_n"]
    return dict(layers=hashes, logits=logits)


def digest(parts):
    h=hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def inspect(d):
    r = attn["inspect"](d)
    carry = re.findall(r"INFERSSD_CARRY_PER_LAYER=(\d+)\b",r["command"])
    assert r["prompt_n"]==8192 and r["task"]=="lookup" and r["arm"]=="plain"
    assert r["groups"] == ([4096,4096] if carry else [8192])
    assert r["joined_tokens"]==8192 and not r["declined"] and r["sparse_effective"]==r["fa_total"]
    assert r["columns_stats"]["gpu_routes"]==r["slot_rows"]
    assert r["columns_stats"]["schedule"] == {"ordered_gpu":r["layer_calls"]}
    for flag in ("INFERSSD_PAIR_ROWS=2048","INFERSSD_EXPERT_UBATCH=2048","INFERSSD_SPARSE_ROWS=1"):
        assert flag+" " in r["command"]
    mode, = re.findall(r"INFERSSD_PAIRED_PREFILL=(serial|shared)\b",r["command"])
    la, = re.findall(r"^prefill\.lookahead = ([01])$", (d/"settings.ssd").read_text(), re.M)
    assert r["p02_first"] in (20,40)
    assert (r["lookahead_reader_bytes"]>0) == (la=="1")
    clipped = r["p02_first"]==20
    if carry:
        assert carry in (["0"],["16"]) and la=="1"
        log=(d/"server.log").read_text(errors="replace").split("| new prompt,")[-1]
        events=parse(log,"[ssd_prefill_carry]")
        assert bool(events) == (carry==["16"])
        assert all(0<=int(e["kept"])<=min(16,int(e["eligible"])) for e in events)
        r["carry_totals"]={k:sum(int(e[k]) for e in events) for k in ("kept","hits","bytes")}
        assert r["layer_calls"] == ((60 if clipped else 80) if mode=="shared" else (103 if clipped else 160))
    else:
        assert r["layer_calls"] == (40 if mode=="shared" else (103 if clipped else 160))
    c = int(carry==["16"]) if carry else int(la)
    factors = f"{int(mode=='shared')}{int(clipped)}{c}"
    full = "INFERSSD_AUDIT_ROUTE_PATH=" in r["command"]
    assert full == ("INFERSSD_AUDIT_LOGITS_PATH=" in r["command"])
    if full:
        r["evidence"] = record(d,r)
    r.update(factors=factors, full=full, pp_s=r["prompt_ms"]*.001,
             pp_gb=r["prefill_total_read_bytes"]*1e-9)
    return r


def effects(rows):
    # ±1 编码的主效应或交互效应，正组均值减负组均值。
    assert {r["factors"] for r in rows}=={f"{i:03b}" for i in range(8)} and len(rows)==8
    result={}
    for size in (1,2,3):
        for combo in itertools.combinations(range(3),size):
            def sign(r):
                return math.prod(1 if r["factors"][i]=="1" else -1 for i in combo)
            result["".join("ABC"[i] for i in combo)]={
                k:2*mean(sign(r)*r[k] for r in rows)
                for k in ["pp_s","pp_gb","prompt_per_second","wall_s","launch_to_client_end_s"]}
    return result


def compare(a,b):
    return dict(layer_diff={k:[i for i,(x,y) in enumerate(zip(a["layers"],b["layers"])) if x[k]!=y[k]]
                            for k in ("rows","before","ids","weights","after")},
                first_logits_equal=a["logits"][0]==b["logits"][0],
                full_logits_equal=a["logits"]==b["logits"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    results=[inspect(p) for p in args.runs]
    assert len({r["input_digest"] for r in results})==1
    assert len({tuple(r["source_hashes"]) for r in results})==1
    assert len({r["run"] for r in results})==len(results)
    assert len({"carry_totals" in r for r in results})==1
    report=dict(rows=results, comparisons={}, third="carry" if "carry_totals" in results[0] else "lookahead")
    for row in results:
        print(row["factors"],row["run"][-6:],row["full"],row["correct"],row["format_ok"],
              round(row["pp_s"],3),round(row["pp_gb"],3),round(row["prompt_per_second"],3),row["output_digest"][:8])
    for flag in (False,True):
        sample=[r for r in results if r["full"]==flag]
        if not sample:
            continue
        report["diagnostic_effects" if flag else "effects"]=effects(sample)
        if flag:
            by={r["factors"]:r["evidence"] for r in sample}
            for k,v in by.items():
                ref="0"+k[1]+"0"
                report["comparisons"][ref+"-"+k]=compare(by[ref],v)
    with args.out.open("x",encoding="utf8") as out:
        json.dump(report,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write("\n")
