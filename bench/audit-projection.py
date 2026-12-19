"""复查混合位宽注意力输出投影的选择范围、显存差、CPU 计时与整题结果。"""
import argparse
import json
from pathlib import Path
import re
import runpy
import shlex

root=Path(__file__).resolve().parent
longread=runpy.run_path(str(root/"audit-attn.py"))
repeats=runpy.run_path(str(root/"report-repeat.py"))
answer=runpy.run_path(str(root/"audit-read-answer.py"))
parse=longread["parse"]


def inspect(folder,facts):
    cmd=(folder/"command.sh").read_text()
    args=shlex.split(cmd)
    assert args[args.index("-ngl")+1]=="9" and "--no-backend-sampling" in args
    count=0
    volume=0
    roles=[]
    if "--override-tensor" in args:
        expr,dev=args[args.index("--override-tensor")+1].split("=")
        assert dev=="CUDA0"
        weights=[t for t in facts["tensors"] if re.search(expr,t["name"])]
        keys={t["name"] for t in weights}
        count=len(keys)//2
        assert count in (8,16)
        assert keys=={f"blk.{i}.attn_output_{a}.weight" for i in range(32-count,32) for a in ("a","b")}
        for t in weights:
            assert t["type"] in ("q5_K","q6_K")
            volume+=t["bytes"]
            roles.append((t["name"],t["type"],t["bytes"]))
    info=repeats["read_run"](folder)
    log=(folder/"server.log").read_text(errors="replace")
    buffers=re.findall(r"CUDA0\s+model buffer size\s*=\s*([\d.]+)\s*MiB",log)
    assert buffers
    events={}
    if "INFERSSD_CPU_OP_PROFILE_US=" in cmd:
        body=log.split("| new prompt,")[-1]
        groups=len(info["groups"])
        decoded=body.split("[ssd_fa_graph]")[groups+1:]
        assert len(decoded)==info["predicted_n"]-1>0
        for label in ("attn_out","attn_wo_a"):
            lanes={}
            for entry in parse("\n".join(decoded),"[ssd_cpu_op]"):
                suffix=re.fullmatch(label+r"-(\d+)",entry.get("name",""))
                if not suffix or entry["op"]!="MUL_MAT":
                    continue
                layer=int(suffix[1])
                assert 0<=layer<32-count
                lanes.setdefault(layer,[]).append(int(entry["us"]))
            assert set(lanes)==set(range(32-count))
            assert all(len(a)<=len(decoded) for a in lanes.values())
            events[label]=dict(rows=sum(map(len,lanes.values())),us=sum(sum(r) for r in lanes.values()),
                               layers=sorted(lanes))
    quality=answer["inspect"](folder) if (folder/"read-vocab.json").exists() else None
    return dict(rows=info,pinned=count,tensors=roles,expected_mib=volume/1048576,
                model_cuda_mib=max(map(float,buffers)),ops=events,read=quality)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--facts",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    facts=json.loads(a.facts.read_bytes())
    results=[inspect(d,facts) for d in a.runs]
    assert len(set(r.resolve() for r in a.runs))==len(a.runs)
    assert len({x["rows"]["input_digest"] for x in results})==1
    for name in ("settings.ssd","hashes.txt"):
        assert len({(r/name).read_bytes() for r in a.runs})==1
    assert {x["pinned"] for x in results}=={0,8,16}
    base,={x["model_cuda_mib"] for x in results if x["pinned"]==0}
    for x in results:
        x["observed_mib"]=x["model_cuda_mib"]-base
        assert abs(x["observed_mib"]-x["expected_mib"])<=.011,(x["observed_mib"],x["expected_mib"])
    with a.out.open("x") as f:
        json.dump(results,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for x in results:
        r=x["rows"]
        print(r["attempt"][-6:],x["pinned"],r["accepted_answer"],r["predicted_n"],
              round(r["prompt_per_second"],2),round(r["predicted_per_second"],3),
              round(r["wall_s"],2),r["gpu_used_peak_mib"],round(x["observed_mib"],2),
              sum(z["us"] for z in x["ops"].values()))
