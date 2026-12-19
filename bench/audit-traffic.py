"""复算解码实读、预读命中、等待和总量。字节分母为流中实际生成的 token 数。"""
import argparse
from hashlib import sha256
import json
import re
import runpy
from pathlib import Path

real = runpy.run_path(str(Path(__file__).with_name("audit-real-1214.py")))
parse = real["audit"]["parse_rows"]


def inspect(d):
    task = json.loads((d/"spec-score.json").read_bytes())["task"]
    info = real["examine"](d) if task in real["CASES"] else real["audit"]["check"](d)
    n = info["predicted_n"]
    settings = dict(l.split(" = ") for l in (d/"settings.ssd").read_text().splitlines()
                    if l.startswith(("prefetch.", "host.", "vram.")))
    depth,readers = [int(settings["prefetch."+key]) for key in ("depth","readers")]
    log = (d/"server.log").read_text(errors="replace")
    budget = int(settings["host.cache_max_bytes"])
    init, = parse(log, "[ssd_cpu_sink] enabled ")
    done, = parse(log, "[ssd_cpu_sink_total]")
    assert int(init["cache_budget"]) == budget and int(done["calls"]) > 0
    assert int(done["read_errors"]) == int(done["fallback_count"]) == 0
    stats = parse(log, "[ssd_cpu_sink_cache] reason=before_destroy")
    if budget:
        cache, = stats
        info["cache"] = {k:int(cache[k]) for k in ("budget_bytes","capacity_bytes","enabled_bytes",
            "valid_bytes","peak_bytes","evictions","pressure_stops","guard_reclaims","shrink_ops","prefill_leases")}
        assert info["cache"]["budget_bytes"] == budget
    else:
        # cpu-runtime.h 在零预算时不打印统计。用初始化、销毁和逐层轨迹共同核实。
        assert not stats and not parse(log, "[ssd_cpu_sink_cache] reason=")
        assert info["decode_cache_hits"] == info["prefetch_reader_bytes"] == 0
        info["cache"] = dict(budget_bytes=0, enabled_bytes=0, disabled=True)
    pref = parse(log,"[ssd_cpu_sink_prefetch] reason=destroy")
    info.update(depth=depth,readers=readers,options=dict(re.findall(r"\bINFERSSD_PREFETCH_(\w+)=([\w.]+)",info["command"])))
    extra = 0
    if depth:
        p, = pref
        cols = ("issued","useful","timely","failed","reader_bytes","spill_us","reader_busy_us","read_us_p50",
                "window_us_p50","no_slot","cancelled","activated","width","declined")
        info["reader"] = values = {k:int(p[k]) for k in cols}
        values["price_declines"] = int(p.get("price_declines",0))
        adaptive="INFERSSD_ADAPT_READERS=1 " in info["command"]
        assert ("parallel_caps" in p)==adaptive
        if adaptive:
            limits=list(map(int,p["parallel_caps"].split(",")))
            assert len(limits)==readers and all(x>=0 for x in limits)
            assert sum(limits)<=values["issued"]
            if values["issued"]:
                assert sum(limits)>0
            values["parallel_caps"]=limits
            values.update({k:int(p[k]) for k in ("ordinary_roles","urgent_roles","role_us_p50")})
            assert 0<=values["ordinary_roles"]+values["urgent_roles"]<=3*values["issued"]
        assert int(p["topk"]) == depth and not values["failed"]
        assert 0 <= values["timely"] <= values["useful"] <= values["issued"]
        if not budget:
            assert not values["issued"] and not values["reader_bytes"]
        extra = values["reader_bytes"]
    else:
        assert all(int(x["reader_bytes"]) == 0 for x in pref)
    issued = visits = logical = vram = ram = unique_ram = 0
    wait = cpu = wall = 0.0
    prefill = []
    per_layer = [[0,0,0,0,0] for _ in range(40)]
    for line in (d/"telemetry.jsonl").open():
        row = json.loads(line)
        if row["ev"] != "ssd.place.layer":
            continue
        if not budget:
            assert row["cache_hit_bytes"] == row["cache_hits"] == 0 and not any(row["cache_hit"])
        if not row["decode"]:
            assert row["success"] and row["wait_io_us"] >= 0
            prefill.append(dict(index=len(prefill), layer=row["layer"], wall_us=row["wall_us"],
                                wait_us=row["wait_io_us"], read_bytes=row["read_bytes"]))
            continue
        il = row["layer"]
        assert il == visits%40 and row["success"]
        selected = row["selected_experts"]
        assert len(selected)==len(set(selected))==len(row["vram_hit"])==len(row["cache_hit"])
        # 每一物理专家只在日志的向量中占一位。多行验证时额外的路由复用按原标量单列。
        assert not any(v and h for v,h in zip(row["vram_hit"],row["cache_hit"]))
        hits = sum(row["cache_hit"])
        assert row["vram_hits"]==sum(row["vram_hit"])
        assert row["cache_misses"]+hits+row["vram_hits"]==len(selected)
        assert 0 <= row["cache_hits"]-hits <= 6*row.get("rows",1)-len(selected)
        unique_ram += hits
        visits += 1
        issued += row["read_bytes"]
        logical += len(selected)
        vram += row["vram_hits"]
        ram += row["cache_hits"]
        wait += row["wait_io_us"]
        cpu += row["compute_us"]
        wall += row["wall_us"]
        cols = (len(selected), row["vram_hits"], hits, row["read_bytes"], row["wait_io_us"])
        for j,num in enumerate(cols):
            per_layer[il][j] += num
    prefill_nodes = real["audit"]["prefill_layers"](log)
    assert len(prefill_nodes)==info["prefill_events"]
    assert [p["layer"] for p in prefill] == [x["layer"] for x in prefill_nodes for _ in x.get("segments",[None])]
    assert sum(p["read_bytes"] for p in prefill)==info["prefill_read_bytes"]
    info.update(prefill_wait_s=sum(p["wait_us"] for p in prefill)/1e6,
                prefill_slowest=sorted(prefill,key=lambda p:p["wait_us"],reverse=True)[:4])
    assert visits == info["decode_events"] and visits > 0 and visits%40 == 0 and n>0
    assert issued==info["decode_read_bytes"] and extra==info["prefetch_reader_bytes"]
    assert issued+extra==info["decode_total_read_bytes"] and vram==info["decode_vram_hits"] and ram==info["decode_cache_hits"]
    info.update(passes=visits//40, unique_requests=logical, unique_ram_hits=unique_ram, per_layer=per_layer,
                extra_cache_counts=ram-unique_ram, unique_misses=logical-vram-unique_ram,
                per_layer_keys=["requests","vram","ram","demand_bytes_read","wait_us"],
                actual_demand_gb_per_token=issued/1e9/n, extra_gb_per_token=extra/1e9/n,
                wait_ms_per_token=wait/1000/n, compute_ms_per_token=cpu/1000/n,
                expert_wall_ms_per_token=wall/1000/n, total_gb_per_pass=(issued+extra)/1e9/(visits//40))
    return info


def verify_matrix(paths, rows):
    designs = {(ram*2**20,d) for ram in (0,1280,4096,8192) for d in (0,2,4,16)}
    signatures, outputs = set(), set()
    for path, row in zip(paths, rows, strict=True):
        designs.remove((row["cache"]["budget_bytes"], row["depth"]))
        assert row["prompt_n"] == 2048 and row["predicted_n"] == 128
        assert row["task"] == "copy-exact" and row["content_correct"] == row["total"] == 6
        assert row["spec_type"] == "draft-dspark" and row["readers"] == 3
        digest = sha256()
        for file in ("hashes.txt","request.json","command.sh","settings.ssd"):
            part = (path/file).read_bytes()
            if file == "command.sh":
                part = part.replace(path.name.encode(), b"<RUN>")
            if file == "settings.ssd":
                part, count = re.subn(rb"^(host\.cache_max_bytes|prefetch\.depth) = \d+$",rb"\1 = *",part,flags=re.M)
                assert count == 2
            digest.update(len(part).to_bytes(8,"little"))
            digest.update(part)
        row["matrix_signature"] = digest.hexdigest()
        signatures.add(row["matrix_signature"])
        outputs.add(tuple(json.loads((path/"spec-score.json").read_bytes())["token_ids"]))
    if designs or len(signatures)!=1 or len(outputs)!=1:
        raise ValueError(f"未测组合 {sorted(designs)}，配置签名 {len(signatures)}，输出序列 {len(outputs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--matrix",action="store_true",help="核对 16 组 RAM 与预读深度对照的设计和完整输出")
    args = ap.parse_args()
    rows = [inspect(p) for p in args.runs]
    if args.matrix:
        verify_matrix(args.runs, rows)
    with args.out.open("x") as f:
        json.dump(rows,f,indent=2,ensure_ascii=False)
        f.write("\n")
    for r in rows:
        print(r["attempt"][-6:], r["task"], r["predicted_n"], r.get("correct",r.get("content_correct")),r["output_digest"][:6],
              *[round(r[k],4) for k in ("predicted_per_second","actual_demand_gb_per_token",
                   "extra_gb_per_token","decode_total_gb_per_token","wait_ms_per_token",
                   "expert_wall_ms_per_token","mem_available_min_gib")],r["cache"]["enabled_bytes"]//1048576)
