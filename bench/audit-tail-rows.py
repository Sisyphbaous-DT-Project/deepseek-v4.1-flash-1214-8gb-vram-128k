#!/usr/bin/env python3
"""将 P02 留下的必要行对齐到未裁剪图末尾，独立核对各层与最后一行。"""
import argparse
import json
from pathlib import Path
import runpy

base=Path(__file__).resolve().parent
fact=runpy.run_path(str(base/"audit-factorial.py"))
paired=fact["paired"]


def read(path):
    r=fact["inspect"](path)
    assert r["full"] and r["factors"][0]=="1"
    source=(path/"server.log").read_text(errors="replace").split("| new prompt,")[0]
    raw,_=paired["routes"](path)
    for q in paired["parse"](source,"[ssd_prefill_union]"):
        assert int(q['rows'])==1
        del raw[int(q["layer"])][0]
    return r,raw


def compare(ref,path):
    a,left=ref
    b,right=read(path)
    assert a["p02_first"]==40 and b["p02_first"]==20 and a["input_digest"]==b["input_digest"]
    assert a["source_hashes"]==b["source_hashes"] and a["factors"][2]==b["factors"][2]
    layers=[]
    for il in range(40):
        n=a["prompt_n"] if il<20 else (1 if il==39 else 2+127*(39-il))
        assert len(left[il])==a["prompt_n"] and len(right[il])>=n
        p,q=left[il][-n:],right[il][-n:]
        differences={}
        for j,name in enumerate(("before","top6","weights","after")):
            bad=[i for i,(u,v) in enumerate(zip(p,q)) if u[j]!=v[j]]
            differences[name]=dict(count=len(bad),first=(bad[0] if bad else None),
                                   last=(bad[-1] if bad else None),last_row=n-1 in bad)
        retained = len(right[il])
        extra = sum(x!=y for x,y in zip(left[il][-retained:-n], right[il][:-n]))
        layers.append(dict(layer=il,needed=n,computed=retained,extra_different=extra,differences=differences))
    diffs=[l for l in layers if any(x["count"] for x in l["differences"].values())]
    required=sum(l["needed"] for l in layers)
    def placement(entry):
        path=Path(entry["run"])/"telemetry.jsonl"
        keys=("selected_experts","vram_hit","cache_hit","gpu_device","read_bytes")
        return [{k:row[k] for k in keys} for line in path.open() if
                (row:=json.loads(line))["ev"]=="ssd.place.layer" and row["decode"]]
    state,other=placement(a),placement(b)
    dif=next((dict(event=i,step=i//40+1,layer=i%40,fields=[k for k in x if x[k]!=y[k]])
              for i,(x,y) in enumerate(zip(state,other)) if x!=y),None)
    one,two=a["evidence"]["logits"],b["evidence"]["logits"]
    return dict(record=b, extra_different=sum(r["extra_different"] for r in layers),
                same_logit_steps=[i for i,(x,y) in enumerate(zip(one,two)) if x==y],
                decode_events=[len(state),len(other)], first_decode_difference=dif, match_first_logits=a["evidence"]["logits"][0]==b["evidence"]["logits"][0],
                match_tokens=a['output_digest']==b['output_digest'], required=required,
                computed=sum(l["computed"] for l in layers), first_different=(diffs[0]["layer"] if diffs else None),
                different_top6_rows=sum(l["differences"]["top6"]["count"] for l in layers),
                different_after_rows=sum(l["differences"]["after"]["count"] for l in layers), layers=layers)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("reference",type=Path)
    cli.add_argument("clipped",nargs="+",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    ref=read(args.reference)
    results=[compare(ref,p) for p in args.clipped]
    for item in results:
        print(item["record"]["run"][-6:], *[item[k] for k in ("required","computed","first_different",
              "different_top6_rows","different_after_rows","match_first_logits","match_tokens")])
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(reference=ref[0],runs=results),f,ensure_ascii=False,indent=2)
        f.write("\n")
