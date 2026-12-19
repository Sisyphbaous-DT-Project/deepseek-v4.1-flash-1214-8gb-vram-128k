"""按真实缩批边界统计执行。提前读取的未用字节只在全程结算，不均摊至各批。"""
import argparse
import json
from pathlib import Path
import runpy

attn=runpy.run_path(str(Path(__file__).with_name("audit-attn.py")))
parse=attn["parse"]


def inspect(d):
    info=attn["inspect"](d,True)
    stream=[json.loads(l) for l in (d/"telemetry.jsonl").open()]
    changes=[i for i,e in enumerate(stream) if e["ev"]=="ssd.prefill.graph"]
    assert changes
    live=stream[changes[0]:]
    batches=[e for e in live if e["ev"]=="ssd.prefill.graph"]
    log=(d/"server.log").read_text(errors="replace").split("| new prompt,")[-1]
    look=[row for row in parse(log,"[ssd_cpu_prefill_lookahead]") if "layer" in row]
    joins={int(e["start"]):int(e["rows"]) for e in parse(log,"[ssd_pair] event=submit")}
    assert len(look)==info["layer_calls"] and all(not int(x["failed"]) for x in look)
    expected=[(0,int(info["refit_events"][0]["selected_ubatch"]))]
    expected.extend((s["start"],s["limit"]) for s in info["resized"])
    assert [(info["prompt_n"]-b["requested_tokens"],b["selected_ubatch"]) for b in batches]==expected
    stages=[]
    cursor=0
    total_rows=0
    widths=[]
    for (begin,limit),first,last in zip(expected,changes,changes[1:]+[len(stream)]):
        assert begin==total_rows
        rows=[e for e in stream[first:last] if e["ev"]=="ssd.prefill.layer"]
        secs=[e for e in stream[first:last] if e["ev"]=="ssd.place.layer" and not e["decode"]]
        assert len(rows)==len(secs)
        if not rows:
            # 连续拒绝可在同一位置缩小多个档位。必须同时有本档内存拒绝和下档记录。
            step=len(stages)
            assert step<len(info["resized"])
            change=info["resized"][step]
            assert change["start"]==begin and change["target"]==limit and change["limit"]<limit
            assert any(f["start"]==begin and int(f["rows"])==limit and f["reason"]=="memory"
                       for f in info["declined"])
        direct=used=hits=landed=wall=wait=experts=slots=shared=0
        groups=[]
        for row,actual in zip(rows,secs):
            p=look[cursor]
            cursor+=1
            assert row["layer"]==actual["layer"]==int(p["layer"])
            assert row["read_bytes"]==actual["read_bytes"] and actual["success"]
            if row["layer"]==0:
                n=row["n_tokens"]
                assert 0<n<=limit
                if total_rows in joins:
                    assert joins[total_rows]==n
                    shared+=n
                total_rows+=n
                groups.append(n)
            direct+=row["read_bytes"]
            slots+=6*row["n_tokens"]
            hits+=int(p["used"])
            landed+=int(p["read"])
            used+=int(p["bytes"])
            experts+=len(actual["selected_experts"])
            wall+=actual["wall_us"]
            wait+=actual["wait_io_us"]
        widths.extend(groups)
        stages.append(dict(start=begin,end=total_rows,limit=limit,groups=groups,
            joined_tokens=shared,layers=len(rows),slots=slots,experts=experts,wall_us=wall,wait_us=wait,
            direct=direct,lookahead_used_bytes=used,used=hits,read=landed))
    assert total_rows==info["prompt_n"] and widths==info["groups"] and cursor==len(look)
    assert sum(x["joined_tokens"] for x in stages)==info["joined_tokens"]
    assert sum(x["slots"] for x in stages)==info["slot_rows"]
    before=sum(e["read_bytes"] for e in stream[:changes[0]] if e["ev"]=="ssd.prefill.layer")
    assert before+sum(x["direct"] for x in stages)==info["prefill_read_bytes"]
    unattributed=info["lookahead_reader_bytes"]-sum(x["lookahead_used_bytes"] for x in stages)
    return dict(run=d.name,stages=stages,refit=info["resized"],declines=info["declined"],
                prefill_total=info["prefill_total_read_bytes"],bootstrap_direct=before,
                ahead_all=info["lookahead_reader_bytes"],ahead_not_in_live_used=unattributed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rows=[inspect(d) for d in args.runs]
    with args.out.open("x") as f:
        json.dump(rows,f,indent=2,ensure_ascii=False)
        f.write("\n")
    for r in rows:
        print(r["run"][-6:],round(r["prefill_total"]/1e9,2),round(r["ahead_not_in_live_used"]/1e9,2))
        for s in r["stages"]:
            print(s["start"],s["end"],s["limit"],len(s["groups"]),s["joined_tokens"],s["layers"],
                  round(s["direct"]/1e9,3),round(s["lookahead_used_bytes"]/1e9,3),round(s["wall_us"]/1e6,3))
