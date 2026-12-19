"""逐层比较实际调用的压缩索引。比较范围只含相同生成前缀。"""
from collections import defaultdict
from pathlib import Path
from struct import unpack
import json
import re
import argparse
import runpy

audit=runpy.run_path(str(Path(__file__).with_name("audit-selection.py")))


def selected(d):
    info=audit["inspect"](d)
    text=(d/"server.log").read_text(errors="replace").split("| new prompt,")[-1]
    sets=defaultdict(dict)
    for m in re.finditer(r"\[ssd_selection\] source=pick-(\d+)-(\d+)-(\d+) pos=(\d+) ids=([0-9,\-]+)",text):
        layer,ratio,offset,q=map(int,m.groups()[:4])
        sets[layer][q]=tuple(int(x)-offset for x in m[5].split(","))
    return (d,info,sets,json.loads((d/"spec-score.json").read_bytes())["token_ids"])


def table(a,b):
    pa,first,x,l=a
    pb,second,y,r=b
    assert first["request_sha256"]==second["request_sha256"] and first["ratios"]==second["ratios"]
    for name in ("hashes.txt","settings.ssd"):
        assert (pa/name).read_bytes()==(pb/name).read_bytes()
    n=first["prompt_n"]
    agree=next((i for i,(u,v) in enumerate(zip(l,r)) if u!=v),min(len(l),len(r)))
    upto=min(agree+1,len(l),len(r))
    rows=[]
    for layer in sorted(x):
        for phase in ("prefill","decode"):
            def eligible(pos):
                return pos<n if phase=="prefill" else n<=pos<n-1+upto
            left,right=x[layer],y[layer]
            queries=[q for q in left if eligible(q)]
            assert set(queries)=={q for q in right if eligible(q)}
            shared=[len(set(left[q]) & set(right[q])) for q in queries]
            rows.append(dict(layer=layer,phase=phase,queries=len(queries),
                             identical=sum(left[q]==right[q] for q in queries),same_set=shared.count(512),
                             shared=sum(shared),union=sum(1024-c for c in shared),
                             min_shared=min(shared,default=None)))
    with (pa/"logits.f32").open("rb") as f,(pb/"logits.f32").open("rb") as g:
        scores=[]
        for step in range(upto):
            head=f.read(12)
            assert g.read(12)==head and unpack("<iii",head)==(0,step,129280)
            u,v=[memoryview(file.read(129280*4)).cast("f") for file in (f,g)]
            assert len(u)==len(v)==129280
            scores.append(dict(step=step,bitwise=u.tobytes()==v.tobytes(),
                max_abs=max(abs(i-j) for i,j in zip(u,v)),mean_abs=sum(abs(i-j) for i,j in zip(u,v))/len(u)))
    return dict(a=pa.name,b=pb.name,same_ids=l==r,common=agree,rows=rows,scores=scores)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference",type=Path)
    cli.add_argument("others",type=Path,nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    data=[selected(p) for p in [args.reference]+args.others]
    comparisons=[table(data[0],d) for d in data[1:]]
    with args.out.open("x") as f:
        json.dump(dict(records=[d[1] for d in data],comparisons=comparisons),f,ensure_ascii=False,indent=2)
        f.write("\n")
    for row in comparisons:
        print(row["a"][-6:],row["b"][-6:],row["common"],row["scores"][0])
        for phase in ("prefill","decode"):
            print(phase,[(r["layer"],r["identical"],r["same_set"],r["min_shared"]) for r in row["rows"] if r["phase"]==phase])
