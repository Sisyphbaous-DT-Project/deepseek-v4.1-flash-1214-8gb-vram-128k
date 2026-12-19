"""普通整块回放与差量提交，按实际绝对位置复算每个部分接受。"""
import argparse
import json
from pathlib import Path
import re
import runpy

base=Path(__file__).resolve().parent
attn=runpy.run_path(str(base/"audit-attn.py"))
parse=attn["parse"]


def inspect(d, task='lookup'):
    cmd=(d/"command.sh").read_text()
    info=attn["inspect"](d,True) if "INFERSSD_TRACE_FA=1 " in cmd else attn["real"]["examine"](d)
    assert info["arm"]=="fixed" and info["task"]==task
    assert "LLAMA_SPEC_REPLAY_BATCH=1 " in cmd
    flag,=re.findall(r"\bLLAMA_SPEC_DIFF_ROLLBACK=([01]) ",cmd)
    log=(d/"server.log").read_text(errors="replace").split("| new prompt,")[-1]
    blocks=parse(log,"speculative block audit:")
    commits=parse(log,"speculative delta commit:")
    assert len(blocks)==info["blocks"]>0
    pos=info["prompt_n"]
    proof=[]
    for b in blocks:
        proposed,accepted=int(b["proposed"]),int(b["accepted"])
        assert 0<=accepted<=proposed and int(b["sampled"])==1+accepted==int(b["replay_rows"])
        assert (int(b["partial"])==1)==(accepted<proposed)
        proof.append(dict(P=pos,C=pos+accepted+1,verify_last=pos+proposed,
                          dropped_rows=proposed-accepted,keep_rows=accepted+1))
        pos+=accepted+1
    assert pos==info["prompt_n"]+info["predicted_n"]-1
    actual=[{k:int(c[k]) for k in proof[0]} for c in commits]
    expected=[b for b in proof if b["dropped_rows"]>0]
    assert len(expected)==info["partial"]
    if flag=="1":
        assert all(b in expected for b in actual)
        assert len(actual)+info["fallback_count"]==len(expected)
        if not info["fallback_count"]:
            assert actual==expected
    else:
        assert not commits and not info["fallback_count"]
    info.update(delta=int(flag),expected_positions=proof,committed_positions=actual,
                odd_protected=sum(b["C"]%2 and b["dropped_rows"]>=2 for b in actual),
                measured_trims=[float(c["trim_ms"]) for c in commits])
    return info


def compare(left,right,task="lookup"):
    a,b=inspect(left,task),inspect(right,task)
    assert (a["delta"],b["delta"])==(0,1)
    def command(r):
        return re.sub(r"\bLLAMA_SPEC_DIFF_ROLLBACK=[01] ","",r["command"].replace(r["attempt"],"RUN"))
    assert command(a)==command(b)
    assert (left/"settings.ssd").read_bytes()==(right/"settings.ssd").read_bytes()
    assert a["input_digest"]==b["input_digest"] and a["source_hashes"]==b["source_hashes"]
    return dict(replay=a,delta=b,equal_positions=a["expected_positions"]==b["expected_positions"],
                equal_outputs=a["output_digest"]==b["output_digest"],
                equal_prefill=a["route_digest"]==b["route_digest"] and bool(a["route_digest"]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("replay",type=Path)
    ap.add_argument("delta",type=Path)
    ap.add_argument("--task",choices=("lookup","lookup-alt","note","code-fix","math-batch-steps"), default="lookup")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    data=compare(args.replay,args.delta,args.task)
    with args.out.open("x") as out:
        json.dump(data,out,ensure_ascii=False,indent=2)
        out.write("\n")
    print(*(data[k] for k in ("equal_positions","equal_prefill","equal_outputs")))
    for r in (data["replay"],data["delta"]):
        print(r["attempt"][-6:],r["prompt_n"],r["correct"],r["format_ok"],r["partial"],r["delta_commits"],
              r["odd_protected"],r["fallback_count"],round(r["rollback_total_ms"],3),
              round(r["predicted_per_second"],4),r["decode_total_gb_per_token"],r["vmhwm_max_gib"],r["gpu_used_peak_mib"])
