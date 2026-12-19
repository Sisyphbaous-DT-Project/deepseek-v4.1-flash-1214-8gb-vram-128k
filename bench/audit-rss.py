"""核对文件页驻留、模型取行结束时的释放、预算收缩和逐步输出。"""
import argparse
import json
import re
import runpy
from pathlib import Path

base=Path(__file__).resolve().parent
attn=runpy.run_path(str(base/"audit-attn.py"))
read=runpy.run_path(str(base/"audit-read-answer.py"))["inspect"]


def inspect(d):
    info=attn["inspect"](d,True)
    audit=read(d)
    assert info["predicted_n"]==len(audit["ids"])
    log=(d/"server.log").read_text(errors="replace")
    pick=attn["parse"]
    detach=pick(log,"[ssd_engram_detach]")
    enabled="INFERSSD_ENGRAM_DETACH=1 " in info["command"]
    if enabled:
        assert len(detach)==len(info["groups"]), (len(detach),info["groups"])
        assert all(m["tables"]==m["ok"]=="1" for m in detach)
    else:
        assert not detach
    retain=pick(log,"[ssd_cpu_sink_cache] reason=retain")
    finish,=pick(log,"[ssd_cpu_sink_cache] reason=before_destroy")
    assert retain
    statuses = [list(map(int,line.split())) for line in (d/"resources.tsv").read_text().splitlines()]
    assert min(len(x) for x in statuses)>=10
    rss=[x for x in statuses if x[0] >= int(float((d/"ready.time").read_text()))]
    assert rss and all(abs(x[3]-sum(x[7:10]))<=16 for x in rss)
    info.update(detach=enabled, detach_count=len(detach),detach_ms=sum(int(r["us"]) for r in detach)/1000,
                file_peak_mib=max(x[8] for x in rss)/1024,anon_peak_mib=max(x[7] for x in rss)/1024,
                file_end_mib=rss[-1][8]/1024,cache_mib=[int(r["enabled_bytes"])/1048576 for r in retain],
                pressure_stops=int(finish["pressure_stops"]),shrink_ops=int(finish["shrink_ops"]),
                answer=audit,settings=(d/"settings.ssd").read_text())
    return info


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    items=[inspect(p) for p in args.runs]
    if len(items)>1:
        ref=items[0]
        def common(item):
            cmd=item["command"].replace(item["run"],"RUN")
            return re.sub(r"INFERSSD_ENGRAM_DETACH=\d+ ","",cmd)
        for item in items[1:]:
            for key in ("input_digest","source_hashes","settings"):
                assert ref[key]==item[key],key
            assert common(ref)==common(item)
            item["same_ids"]=item["output_digest"]==ref["output_digest"]
            item["same_steps"]=[i for i,(u,v) in enumerate(zip(ref["answer"]["logits"],item["answer"]["logits"]))
                                if u["sha256"]==v["sha256"]]
    with args.out.open("x") as out:
        json.dump(items,out,ensure_ascii=False,indent=2)
        out.write("\n")
    for r in items:
        print(r["run"][-6:],r["detach"],r["correct"],r["detach_count"],r["detach_ms"],
              *[round(r[k],3) for k in ("file_peak_mib","anon_peak_mib","file_end_mib",
                 "prompt_per_second","predicted_per_second","proc_io_read_gb")],
              round(min(r["cache_mib"])),r["pressure_stops"],r["shrink_ops"],r.get("same_steps"))
