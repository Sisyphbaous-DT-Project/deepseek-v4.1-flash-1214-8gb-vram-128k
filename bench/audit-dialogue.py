"""逐轮核对自然结束、历史消息、复用量、SSE、内容和验证器记录。"""
from pathlib import Path
import argparse
import json
import runpy

base=Path(__file__).resolve().parent
client=runpy.run_path(str(base/"run-dialogue.py"))
summary=runpy.run_path(str(base/"summarize-spec-run.py"))["summarize"]
hooks=runpy.run_path(str(base/"audit-1214.py"))
parse=hooks["parse_rows"]


def check_cost(log, windows, rows, cmd):
    # 逐步重建硬件计时样本的权重。接受率历史单独在每次 begin 后核查。
    params, = parse(log, "[ssd_draft_cost] policy=")
    assert params["policy"] == "cost_dp" and int(params["capacity"]) > 0
    cap = int(params["capacity"])
    reset = "INFERSSD_DRAFT_RESET_COST=1 " in cmd
    assert len(parse(log,"[ssd_draft_start]")) == len(rows)
    for i, (window, row) in enumerate(zip(windows, rows, strict=True)):
        init, = parse(window,"[ssd_draft_start]")
        assert int(init["reset"]) == reset and int(init["offered"]) == 0
        if i == 0 or reset:
            weights = dict(plain=0, row=0, draft=0)
            means = dict(plain=0., row=0., draft=0.)
        for key in weights:
            assert int(init[key+"_n"]) == weights[key]
            assert abs(float(init[key+"_ms"])-means[key]) < .003
        logs = parse(window,"[ssd_draft_cost] source=")
        plans = parse(window,"[ssd_draft_budget]")
        assert logs and len(logs) == len(plans)
        seen = first = False
        for obs, plan in zip(logs, plans, strict=True):
            ds = obs["source"] == "dspark"
            n = int(obs["proposed"])
            step, draft = float(obs["step_ms"]), float(obs["draft_ms"])
            cold = ds and n > 0 and not first
            assert int(plan["cold"]) == cold
            first |= cold
            if not n and step > draft:
                if seen:
                    weights["plain"] = min(cap, weights["plain"]+1)
                seen = True
            if ds:
                weights["draft"] = min(cap, weights["draft"]+1)
                means["draft"] += (draft-means["draft"])/weights["draft"]
                if not cold and n > 0 and float(obs["plain_ms"]) > 0 and step >= draft:
                    weights["row"] = min(cap, weights["row"]+1)
            assert weights["row"] == int(plan["samples"])
            for k in ("plain","row"):
                means[k] = float(obs[k+"_ms"])
        assert sum(int(x["proposed"]) for x in logs) == row["proposed"]
        assert sum(int(x["accepted"]) for x in logs) == row["accepted"]
        row.update(cost_start=init,cost_end_weights=weights.copy(),cost_end_ms=means.copy(),
                   cost_calls=len(logs),empty_proposals=sum(x["source"]=="dspark" and x["proposed"]=="0" for x in logs),
                   cold_probes=sum(int(p["cold"]) for p in plans))


def inspect(root):
    d=root/"multiturn"
    rows=json.loads((d/"dialogue.json").read_bytes())
    assert [r["label"] for r in rows]==["turn1","turn2","turn3","cold"]
    scenario=(d/"scenario.txt").read_text().strip() if (d/"scenario.txt").exists() else "note"
    assert scenario in ("note","book")
    turns=client["BOOK_TURNS" if scenario=="book" else "TURNS"]
    grader=client["grade_book" if scenario=="book" else "grade"]
    previous=None
    for i,r in enumerate(rows):
        here=d/r["label"]
        req=json.loads((here/"request.json").read_bytes())
        messages=json.loads((here/"messages.json").read_bytes())
        events=[json.loads(l[5:]) for l in (here/"response.sse").read_bytes().splitlines()
                if l.startswith(b"data:") and l[5:].strip() not in [b"",b"[DONE]"]]
        end=events.pop()
        assert end==json.loads((here/"completion.json").read_bytes()) and end["stop"]
        assert not end.get("truncated") and end["stop_type"]==r["stop"]=="eos" and end["id_slot"]==0
        assert all(not e["stop"] for e in events)
        text="".join(e.get("content","") for e in events)
        ids=[t for e in events for t in e.get("tokens",[])]
        assert ids==r["tokens"] and text==r["text"] and ids[-1]==1
        assert r["timings"]==end["timings"]
        t=r["timings"]
        assert len(ids)==t["predicted_n"] and len(req["prompt"])==t["cache_n"]+t["prompt_n"]
        assert req["prompt"][:2]==[0,128803] and req["prompt"][-2:]==[128804,128822]
        assert req["temperature"]==0 and req["seed"]==1234
        assert req["cache_prompt"]==(i in (1,2))
        if i==0:
            assert len(messages)==1 and messages[0]["role"]=="user"
            if scenario=="book":
                assert messages[0]["content"]==client["BOOK_OPENING"]
            else:
                assert len(req["prompt"])==2048
            assert t["cache_n"]==0
        elif i in (1,2):
            assert messages==previous[1]+[dict(role="assistant",content=previous[2]["text"]),
                                          dict(role="user",content=turns[i][0])]
            last=previous[0]["prompt"]+previous[2]["tokens"]
            assert r["lcp"]==client["common"](last,req["prompt"])
            assert t["cache_n"]<=r["lcp"]
            r["resident_match"]=t["cache_n"]==len(last)-1 and r["lcp"]>=len(last)-1
        else:
            assert messages==previous[1] and req==dict(previous[0],cache_prompt=False)
            assert t["cache_n"]==0
        for k,v in grader(min(i,2),text).items():
            assert r[k]==v
        r["request_sha"]=hooks["digest"](req)
        r["id_sha"]=hooks["digest"](ids)
        previous=(req,messages,r)
    assert not (root/"watchdog.log").read_text().strip()
    assert not (root/"gpu-sampler.log").read_text().strip()
    log=(root/"server.log").read_text(errors="replace")
    blocks=parse(log,"speculative block audit:")
    for x in blocks:
        for name in ("sampled","accepted"):
            assert x[name]==x[name+"_argmax_checked"]==x[name+"_argmax_matched"]
    assert sum(int(b["proposed"]) for b in blocks)==sum(r["timings"].get("draft_n",0) for r in rows)
    assert sum(int(b["accepted"]) for b in blocks)==sum(r["timings"].get("draft_n_accepted",0) for r in rows)
    windows=log.split("| new prompt,")[1:]
    assert len(windows)==len(rows)
    telemetry=[json.loads(line) for line in (root/"telemetry.jsonl").read_bytes().splitlines()]
    starts=[i for i,r in enumerate(telemetry) if r["ev"]=="ssd.prefill.graph"]
    assert len(starts)==len(rows)
    for r,window,start,end in zip(rows,windows,starts,starts[1:]+[len(telemetry)]):
        verify=parse(window,"speculative block audit:")
        t=r["timings"]
        r["proposed"]=sum(int(x["proposed"]) for x in verify)
        r["accepted"]=sum(int(x["accepted"]) for x in verify)
        assert r["proposed"]==t.get("draft_n",0) and r["accepted"]==t.get("draft_n_accepted",0)
        r["partial"]=sum(int(x["partial"]) for x in verify)
        r["delta"]=window.count("speculative delta commit:")
        r["fallback"]=window.count("speculative delta commit unavailable")
        for name in ("draft_ms","recompute_ms","decode_ms","ckpt_ms"):
            r[name]=sum(float(x[name]) for x in verify)
        r["blocks"]=len(verify)
        calls=[x for x in telemetry[start:end] if x["ev"]=="ssd.place.layer"]
        assert calls and all(x["success"] for x in calls)
        r["prefill_direct_bytes"]=sum(x["read_bytes"] for x in calls if not x["decode"])
        r["decode_demand_bytes"]=sum(x["read_bytes"] for x in calls if x["decode"])
        r["wait_io_ms"]=sum(x["wait_io_us"] for x in calls if x["decode"])/1000
        r["first_block_ms"]=float(verify[0]["step_ms"]) if verify else None
    cmd=(root/"command.sh").read_text()
    if "[ssd_draft_start]" in log and "INFERSSD_DRAFT_POLICY=cost_dp " in cmd:
        check_cost(log, windows, rows, cmd)
    return dict(name=root.name,scenario=scenario,turns=rows,resources=summary(root),all_correct=all(r["correct"] and r["format_ok"] for r in rows),
                full_reuse=all(r["resident_match"] for r in rows[1:3]),same_final=rows[2]["tokens"]==rows[3]["tokens"],
                blocks=len(blocks),partial=sum(int(b["partial"]) for b in blocks),
                delta=log.count("speculative delta commit:"),fallback=log.count("speculative delta commit unavailable"),
                startup=float((root/"ready.time").read_text())-float((root/"launch.time").read_text()),
                total=float((root/"client-end.time").read_text())-float((root/"launch.time").read_text()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    result=[inspect(run) for run in args.runs]
    for r in result:
        print(r["name"][-6:],r["all_correct"],r["full_reuse"],r["same_final"],r["blocks"],r["partial"],r["delta"])
        for x in r["turns"]:
            t=x["timings"]
            print(x["label"],t["cache_n"],x["lcp"],t["predicted_n"],round(x["first"],3),round(t["predicted_per_second"],3))
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write("\n")
