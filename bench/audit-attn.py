#!/usr/bin/env python3
"""从运行记录核对真正被调度的 FA 和索引器，保留分组、设备及任务结果。"""
from collections import Counter
import argparse, json, runpy, shlex
from pathlib import Path

root = Path(__file__).resolve().parent
real = runpy.run_path(str(root/"audit-real-1214.py"))
parse = real["audit"]["parse_rows"]


def verify_layout(log, row, env, ops, refit):
    """按执行顺序追踪缩批。失败图不消费任何 token，每次成功图都受当时的上限约束。"""
    changes=parse(log,"[ssd_cpu_prefill_graph]")
    memo=None
    if changes[0]["event"]=="memo_target":
        memo=changes.pop(0)
        assert int(memo["requested_tokens"])==row["prompt_n"] and len(changes)>=2
        assert changes[0]["event"]=="activate"
        assert 0<int(memo["memo_ubatch"])<int(memo["raw_target"])<=int(changes[0]["configured_max"])
        assert memo["memo_ubatch"]==changes[0]["selected_ubatch"]
        assert 0<=float(memo["avail_mib"])<float(memo["needed_mib"]) and float(memo["bytes_per_tok"])>0
        row["memo_target"]=memo
    assert all(c["event"]=="fallback" for c in changes[1:-1])
    assert changes[0]["event"]=="activate" and changes[-1]["event"]=="release"
    assert int(changes[0]["requested_tokens"])==row["prompt_n"]
    assert int(changes[-1]["decode_graph_restored"])==1
    prefix=ops[:len(row["groups"])]
    limit=int(changes[0]["selected_ubatch"])
    left=row["prompt_n"]
    submitted, native, resized, failed = [], [], [], []
    active=None
    cursor=0
    for line in log.splitlines():
        if "[ssd_pair] event=submit" in line:
            assert active is None and cursor < len(prefix)
            active,=parse(line,"[ssd_pair]")
            assert int(active["start"])==row["prompt_n"]-left
            submitted.append(active)
        elif "[ssd_pair] event=finish" in line:
            done,=parse(line,"[ssd_pair]")
            assert active and active.get("seen") and done["status"]=="0" and done["rows"]==active["rows"]
            active=None
        elif "[ssd_pair] event=decline" in line:
            ev,=parse(line,"[ssd_pair]")
            assert refit and active is None and cursor<len(prefix)
            assert 0<int(ev["rows"])<=min(left,limit)
            failed.append(dict(ev,start=row["prompt_n"]-left))
        elif "[ssd_cpu_prefill_graph] event=fallback" in line:
            change,=parse(line,"[ssd_cpu_prefill_graph]")
            assert refit and active is None and cursor<len(prefix)
            target,selected=int(change["target_ubatch"]),int(change["selected_ubatch"])
            assert int(change["requested_tokens"])==left and 0<selected<=target<=limit,(change,left,limit)
            recovery=dict(start=row["prompt_n"]-left,limit=selected,target=target)
            if int(change.get("retry_join",0)):
                assert change["retry_join"]=="1" and env.get("INFERSSD_PAIR_REFIT")=="1"
                assert env.get("INFERSSD_PAIRED_PREFILL")=="shared"
                u=int(env["INFERSSD_PAIR_ROWS"])
                assert selected==(target-1)//u*u and 2*u<=selected<target<=8*u
                assert failed and failed[-1]["start"]==recovery["start"]
                assert failed[-1]["reason"]=="memory" and int(failed[-1]["rows"])==target
                recovery["retry_join"]=True
            limit=selected
            resized.append(recovery)
        elif "[ssd_fa_graph]" in line:
            number=cursor
            cursor+=1
            if number>=len(prefix):
                assert not left and active is None
                continue
            graph=prefix[number]
            total=graph["rows"]
            assert 0<total<=min(left,limit)
            start=row["prompt_n"]-left
            if active:
                micro,count=int(active["micro"]),int(active["pieces"])
                assert "seen" not in active and int(active["rows"])==total
                widths=[total-(count-1)*micro]+[micro]*(count-1)
                assert 2<=count<=8 and 1<widths[0]<=micro
                assert widths[0]==micro or env.get("INFERSSD_PAIR_PARTIAL")=="1"
                active["seen"]=True
            else:
                micro=total
                widths=[total]
                if env.get("INFERSSD_PAIRED_PREFILL")=="shared" and total>int(env["INFERSSD_PAIR_ROWS"]):
                    u=int(env["INFERSSD_PAIR_ROWS"])
                    declined=any(ev["start"]==start and int(ev["rows"])==total for ev in failed)
                    # 只有实际减小上限后，无法按指定微批拼接的图才允许无单独拒绝记录。
                    partial=total%u
                    unsupported=total>8*u or partial==1 or (partial>0 and env.get("INFERSSD_PAIR_PARTIAL")!="1")
                    assert refit and (declined or ((resized or memo) and unsupported)),(number,start,total,u,limit)
                    native.append(dict(start=start,rows=total,limit=limit,reason="decline" if declined else "refit"))
            assert graph["q"]==micro
            last=active and total==left
            calls=0
            for width in widths:
                left-=width
                if env.get("INFERSSD_P02_WHOLE_BATCH")=="2":
                    calls+=sum(not last or i<row["p02_first"] or
                               left<micro*(1+(39-i)*((127+micro-1)//micro)) for i in range(40))
                else:
                    calls+=sum(width==1 or i<row["p02_first"] or left<2+(39-i)*127 for i in range(40))
            assert calls==graph["dense"]+graph["sparse"]+graph["range"],(number,calls,graph)
    assert not left and active is None and cursor==len(ops)
    assert all(part.get("seen") for part in submitted)
    if submitted and not refit:
        assert len(submitted)==len(prefix)
    row.update(refit_events=changes,declined=failed,joined_tokens=sum(int(x["rows"]) for x in submitted),
               resized=resized,native_after_decline=native)
    return submitted


def inspect(d, refit=False):
    row = real["examine"](d)
    args = shlex.split(row["command"])
    env = dict(s.split("=", 1) for s in args if "=" in s)
    assert env["INFERSSD_TRACE_FA"] == "1"
    sparse_requested = int(env["GGML_FA_SPARSE_IDX"])
    assert sparse_requested in (0, 1)
    log = (d/"server.log").read_text(errors="surrogateescape").split("| new prompt,")[-1]
    ops = [{k:int(v) for k,v in op.items()} for op in parse(log, "[ssd_fa_graph]")]
    prefix, generated = ops[:len(row["groups"])], ops[len(row["groups"]):]
    assert prefix and generated
    assert [op["rows"] for op in prefix] == row["groups"]
    for op in ops:
        masks = op["dense"] + op["sparse"] + op["range"]
        assert masks == op["cpu"] + op["gpu"] + op["other"] > 0, op
        assert (op["idx"] > 0) == (op["sparse"] > 0)
        assert sparse_requested or op["sparse"] == 0
        assert 0 < op["q"] <= op["rows"] and op["kv"] > 0
    assert all(op["dense"] + op["sparse"] + op["range"] == 40 for op in generated)
    submits = verify_layout(log, row, env, ops, refit)
    cols = parse(log, "[ssd_cpu_columns]")
    sched = parse(log, "[ssd_cpu_prefill_schedule]")
    stats = dict(schedule=dict(Counter(x["rule"] for x in sched)), columns=len(cols))
    for k in ("compute_us","total_us","wait_io_us","input_us","tokens","quant_rows"):
        if cols and all(k in x for x in cols):
            stats[k] = sum(int(x[k]) for x in cols)
    events = [json.loads(line) for line in (d/"telemetry.jsonl").open()]
    start = next(i for i,e in enumerate(events) if e["ev"] == "ssd.prefill.graph")
    layers = [e for e in events[start:] if e["ev"] == "ssd.prefill.layer"]
    # 分组后每次物理执行都有列统计，一次图层事件则覆盖全部连续分段。
    logical = real["audit"]["prefill_layers"](log)
    assert [(e["layer"],e["n_tokens"]) for e in layers] == [(x["layer"],x["rows"]) for x in logical]
    expected = [(x["layer"],part["length"]) for x in logical
                for part in x.get("segments",[{"length":x["rows"]}])]
    assert len(expected) == row["layer_calls"] == len(cols)
    assert expected == [(int(c["layer"]),int(c["tokens"])) for c in cols]
    stats["gpu_routes"] = sum(e["gpu_routes"] for e in layers)
    assert 0 <= stats["gpu_routes"] <= row["slot_rows"]
    if "quant_rows" in stats:
        assert 0 <= stats["quant_rows"] <= stats["tokens"]
        if env.get("INFERSSD_LAZY_QUANT") != "1":
            assert stats["quant_rows"] == stats["tokens"]
        elif stats["gpu_routes"] == row["slot_rows"]:
            assert stats["quant_rows"] == 0
    row.update(sparse_requested=sparse_requested, fa_prefill=prefix, fa_decode=generated,
               sparse_effective=sum(op["sparse"] for op in prefix),
               fa_total=sum(op["cpu"]+op["gpu"]+op["other"] for op in prefix),
               columns_stats=stats, join=[int(x["nodes"]) for x in submits],
               lazy=int(env.get("INFERSSD_LAZY_QUANT", "0")), pack=int(env.get("INFERSSD_PAIR_PACK", "0")),
               draft_max=int(args[args.index("--spec-draft-n-max")+1]) if "--spec-draft-n-max" in args else 0)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refit", action="store_true", help="逐批检查引擎准入缩批后的原生图和共享图")
    opt = parser.parse_args()
    rows = [inspect(d, opt.refit) for d in opt.runs]
    assert len({r["run"] for r in rows}) == len(rows)
    for case in {(r["task"],r["prompt_n"]) for r in rows}:
        same = [r for r in rows if (r["task"],r["prompt_n"]) == case]
        assert len({r["input_digest"] for r in same}) == 1
    for r in rows:
        print(r["run"][-6:], r["task"], r["prompt_n"], r["draft_max"], r["pack"], r["lazy"],
              str(r["sparse_effective"])+"/"+str(r["fa_total"]), r["correct"], r["format_ok"],
              r["output_digest"][:8], *[round(r[k],4) for k in (
                  "prompt_per_second","first_token_s","predicted_per_second","decode_total_gb_per_token")],
              r["gpu_used_peak_mib"], r["columns_stats"].get("quant_rows"))
    with opt.out.open("x", encoding="utf-8") as dst:
        json.dump(rows, dst, ensure_ascii=False, indent=2)
        dst.write("\n")
