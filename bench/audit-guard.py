"""对固定 CPU 专家、整批滑窗保护与全量计算逐行比较。"""
import argparse
import json
from pathlib import Path
import re
import runpy

paired = runpy.run_path(str(Path(__file__).with_name("audit-paired.py")))


def inspect(a,b):
    for d,tail in ((a,0),(b,20)):
        cmd=(d/"command.sh").read_text()
        assert f"INFERSSD_P02_REQUEST_LAYERS={tail} " in cmd and "INFERSSD_P02_WHOLE_BATCH=2 " in cmd
        assert "INFERSSD_PAIRED_PREFILL=shared " in cmd and "LLAMA_GRAPH_REUSE_DISABLE=1 " in cmd
        assert (d/"profile.txt").read_text().startswith("numeric ")
    for key in ("settings.ssd","profile.txt","hashes.txt"):
        assert (a/key).read_bytes()==(b/key).read_bytes(), key
    x,y=paired["check"](a),paired["check"](b)
    logits=paired["audit"]["compare"](x[1],y[1])
    rows=len(x[0][0])
    tile=int(re.search(r"INFERSSD_PAIR_ROWS=(\d+)",cmd)[1])
    assert rows%tile==0 and 128<=tile<rows
    layers=[]
    for i in range(40):
        n=rows if i<20 else min(rows,tile*(40-i))
        assert len(x[0][i])==rows and len(y[0][i])==n
        changed=[sum(p[k]!=q[k] for p,q in zip(x[0][i][-n:],y[0][i])) for k in range(4)]
        layers.append(dict(layer=i,retained=n,different=changed))
    def decode(d):
        seq=[e for line in (d/"telemetry.jsonl").open()
             if (e:=json.loads(line))["ev"]=="ssd.place.layer" and e["decode"]]
        assert seq and all(e["success"] and not e["vram_hits"] and e["layer"]==i%40 for i,e in enumerate(seq))
        return seq
    u,v=decode(a),decode(b)
    assert len(u)==len(v)==(len(logits["rows"])-1)*40
    different={k:sum(p[k]!=q[k] for p,q in zip(u,v)) for k in
               ("selected_experts","gpu_device","vram_hit","cache_hit","read_bytes")}
    return dict(runs=[x[2],y[2]],retained=sum(l["retained"] for l in layers),
                layers=layers,fields=["input","ids","weights","output"],logits=logits,
                decode_events=len(u),decode_different=different)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("full",type=Path)
    cli.add_argument("guard",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    proof=inspect(args.full,args.guard)
    with args.out.open("x") as f:
        json.dump(proof,f,indent=2,ensure_ascii=False)
        f.write("\n")
    print(proof["retained"],proof["decode_events"],proof["decode_different"],proof["logits"]["all_equal"])
    assert all(not any(l["different"]) for l in proof["layers"])
    assert proof["decode_different"]["selected_experts"]==0
    assert all(proof["logits"][k] for k in ("all_equal","top_equal","ids_equal"))
