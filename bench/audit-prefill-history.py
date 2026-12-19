"""跨批实际集合回放及在线预读预测核对。"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import re
import runpy

attn=runpy.run_path(str(Path(__file__).with_name("audit-attn.py")))
parse=attn["parse"]


def replay(path):
    layers=defaultdict(list)
    active=False
    for line in (path/"telemetry.jsonl").open():
        ev=json.loads(line)
        if ev["ev"]=="ssd.prefill.graph":
            active=True
        if active and ev["ev"]=="ssd.place.layer" and not ev["decode"]:
            layers[ev["layer"]].append(set(ev["selected_experts"]))
    lengths={len(layers[i]) for i in range(20)}
    assert len(lengths)==1 and next(iter(lengths))>1
    scores={}
    for decay in (0,.5,.75,.875,1):
        tp=fn=fp=transitions=0
        loss=0
        for i in range(20):
            hist=[0.]*384
            n=0
            for ids in layers[i]:
                if n:
                    keep={j for j,f in enumerate(hist) if f>=n/2}
                    tp+=len(keep&ids)
                    fn+=len(ids-keep)
                    fp+=len(keep-ids)
                    loss+=sum((float(j in ids)-f/n)**2 for j,f in enumerate(hist))
                    transitions+=1
                n=n*decay+1
                hist=[x*decay+float(j in ids) for j,x in enumerate(hist)]
        scores[str(decay)]=dict(true_hits=tp,extra=fp,miss=fn,loss=loss/(384*transitions),transitions=transitions)
    return dict(run=path.name,estimates=scores)


def align_forecasts(log):
    # 同一层和同一宽度可能出现多次。每份预测只能归属刚开始、尚未结算的那次调用。
    current=None
    scored=False
    observed={}
    for line in log.splitlines():
        if "[ssd_prefill_union]" in line:
            assert current is None
            current,=parse(line,"[ssd_prefill_union]")
            scored=False
        elif "[ssd_prefill_history]" in line:
            assert current is not None and not scored
            raw,=parse(line,"[ssd_prefill_history]")
            f={k:float(v) for k,v in raw.items()}
            layer=int(current["layer"])
            rows=int(current["rows"])
            assert (layer,rows)==(f["layer"],f["rows"]) and observed.get(layer)==rows
            assert f["experts"]==384 and all(f[k].is_integer() and f[k]>=0 for k in ("tp","fp","fn"))
            assert f["tp"]+f["fp"]+f["fn"]<=f["experts"] and int(current["union"])==f["tp"]+f["fn"]
            assert 0<=f["adjusted"]<=f["experts"] and 0<=f["raw"]<=f["experts"]
            scored=True
            yield f
        elif "[ssd_cpu_prefill_lookahead]" in line:
            row,=parse(line,"[ssd_cpu_prefill_lookahead]")
            if "layer" in row:
                assert current is not None and row["layer"]==current["layer"]
                observed[int(row["layer"])]=int(current["rows"])
                current=None
    assert current is None


def live(path):
    info=attn["inspect"](path,True)
    log=(path/"server.log").read_text(errors="replace").split("| new prompt,")[-1]
    options=re.findall(r"\bINFERSSD_PREFILL_HISTORY=(rank|half)\b",info["command"])
    forecasts=list(align_forecasts(log))
    assert len(options)<=1 and bool(options)==bool(forecasts)
    truth=parse(log,"[ssd_prefill_union]")
    ahead=[a for a in parse(log,"[ssd_cpu_prefill_lookahead]") if "layer" in a]
    assert len(ahead)==len(truth) and all(int(a["failed"])==0 for a in ahead)
    totals=defaultdict(float)
    for f in forecasts:
        for k in ("tp","fp","fn","experts","raw","adjusted"):
            totals[k]+=f[k]
    info.update(mode=options[0] if options else "base",groups_scored=len(forecasts),
                totals=dict(totals),lookahead_reads=sum(int(x["read"]) for x in ahead),
                lookahead_unused=sum(int(x["unused"]) for x in ahead))
    return info


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path,nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    data=[(replay if args.replay else live)(p) for p in args.runs]
    if not args.replay:
        assert len({r["input_digest"] for r in data})==len({tuple(r["source_hashes"]) for r in data})==1
        assert len({(p/"settings.ssd").read_bytes() for p in args.runs})==1
        key=lambda r:re.sub(r"\bINFERSSD_PREFILL_HISTORY=\w+ ","",r["command"].replace(r["attempt"],"RUN"))
        assert len({key(r) for r in data})==1
    with args.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    if not args.replay:
        for t in data:
            d=t["totals"]
            print(t["run"][-6:],t["mode"],t["groups_scored"],t["correct"],t["route_digest"][:9],
                  round(t["prompt_per_second"],2),round(t["prefill_total_read_bytes"]/1e9,3),
                  round(t["lookahead_reader_bytes"]/1e9,3),t["lookahead_reads"],t["lookahead_unused"],
                  [round(d[k]/d["experts"],5) for k in ("raw","adjusted")] if d else [])
