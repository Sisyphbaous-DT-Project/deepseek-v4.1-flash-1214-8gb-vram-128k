"""复核实际解码决策、生成上限、全块冷启动、接受数和验证宽度。"""
from collections import Counter
import argparse
import json
from pathlib import Path
import runpy

traffic=runpy.run_path(str(Path(__file__).with_name("audit-traffic.py")))
parse=traffic["parse"]


def inspect(d):
    r=traffic["inspect"](d)
    log=(d/"server.log").read_text(errors="replace")
    cmd=r["command"]
    configs=[x for x in parse(log,"[ssd_draft_cost]") if "policy" in x]
    cfg,=configs
    policy=cfg["policy"]
    assert policy in ("measured","cost_dp") and f"INFERSSD_DRAFT_POLICY={policy} " in cmd
    header=int(cfg["capacity"])
    bounds=parse(log,"[ssd_draft_budget]")
    steps=[x for x in parse(log,"[ssd_draft_cost]") if "source" in x]
    blocks=parse(log,"speculative block audit:")
    assert [(int(s["proposed"]),int(s["accepted"])) for s in steps if int(s["proposed"])]==[
        (int(b["proposed"]),int(b["accepted"])) for b in blocks]
    assert len(bounds)==(len(steps) if policy=="cost_dp" else 0)
    heads=parse(log,"[dspark_conf]")
    assert [int(h["got"]) for h in heads]==[int(s["proposed"]) for s in steps if s["source"]=="dspark"]
    score=json.loads((d/"spec-score.json").read_bytes())
    budget=json.loads((d/"request.json").read_bytes())["n_predict"]
    emitted=1
    seen=False
    hits=Counter()
    observed=[]
    for i,e in enumerate(steps):
        src=e["source"]
        k,a=int(e["proposed"]),int(e["accepted"])
        left=budget-emitted
        assert src in ("plain","dspark","suffix") and 0<=a<=k<left and (src!="plain" or k==0)
        assert int(e["skip"])>=0 and 0<=float(e["cutoff"])<=1
        warm=src=="dspark" and k>0 and not seen
        if bounds:
            b=bounds[i]
            assert int(b["left"])==left and int(b["cold"])==int(warm), (b,left,warm)
            assert 0<=int(b["forecast"])<=int(b["cap"])<=header
            if src=="dspark":
                assert k<=int(b["cap"])
                if warm:
                    assert int(b["samples"])==0 and float(e["row_ms"])==0
        seen=seen or warm
        hits[src]+=1
        observed.append(dict(start=emitted,source=src,width=k,accept=a,ms=float(e["step_ms"]),
                        draft_ms=float(e["draft_ms"]),plain_ms=float(e["plain_ms"]),extra_ms=float(e["row_ms"]),
                        skip=int(e["skip"]),cold=warm,forecast=int(bounds[i]["forecast"]) if bounds else None))
        emitted+=a+1
    assert emitted==r["predicted_n"]==len(score["token_ids"]), (emitted,r["predicted_n"])
    r.update(policy=policy,decisions=observed,source_count=dict(hits),
             width_count=dict(Counter(x["width"] for x in observed if x["source"]=="dspark")),
             clipped=sum(int(h["got"])<int(h["count"]) for h in heads),draft_calls=len(heads))
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    items=[inspect(d) for d in args.runs]
    with args.out.open("x") as f:
        json.dump(items,f,indent=2,ensure_ascii=False)
        f.write("\n")
    for r in items:
        print(r["run"][-6:],r["policy"],r["task"],r["predicted_n"],r.get("correct",r.get("content_correct")),
              r["source_count"],r["width_count"],r["clipped"],round(r["predicted_per_second"],4),
              r["decode_total_gb_per_token"])
