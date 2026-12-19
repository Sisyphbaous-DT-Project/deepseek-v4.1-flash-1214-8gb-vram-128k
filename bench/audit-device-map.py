"""把每个专家的实际分配与路由文件、每层完成计数和首处输出差异对应起来。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import struct

audit=runpy.run_path(str(Path(__file__).with_name("audit-paired.py")))
parse=audit['parse']


def examine(path):
    rows,counts=audit["routes"](path)
    prefix,body=(path/"server.log").read_text(errors="replace").split("| new prompt,")
    probes=parse(prefix,"[ssd_prefill_union]")
    observed=parse(body,"[ssd_prefill_assignment]")
    sources=parse(body,"[ssd_cpu_prefill_sources]")
    assert len(observed)==len(sources)==len(counts)-len(probes)==40
    for i,q in enumerate(probes):
        layer,n=int(q["layer"]),int(q["rows"])
        assert counts[i]==(layer,n)
        del rows[layer][:n]
    mapped={}
    for n,(track,source) in enumerate(zip(observed,sources)):
        layer=int(track["layer"])
        assert n==layer==int(source["layer"]) and len(rows[layer])==int(track["rows"])
        lanes=track["lanes"]
        assert len(lanes)==384 and set(lanes)<=set(".CVSR")
        ids=[struct.unpack("<6i",row[1]) for row in rows[layer]]
        used=Counter(k for row in ids for k in row)
        assert set(used)=={i for i,t in enumerate(lanes) if t!='.'}
        for letter,label in zip('VSR',('vram','ssd_gpu','ram_gpu')):
            experts=[i for i in used if lanes[i]==letter]
            assert len(experts)==int(source[label+"_experts"])
            assert sum(used[i] for i in experts)==int(source[label+"_routes"])
        mapped[layer]=lanes
    return rows,mapped


def difference(a,b):
    x,x_map=examine(a)
    y,y_map=examine(b)
    assert [len(x[i]) for i in range(40)]==[len(y[i]) for i in range(40)]
    head=next((i for i in range(40) if x[i]!=y[i]),None)
    result=dict(a=a.name,b=b.name,first=head)
    if head is None:
        return result
    assert all(u[:3]==v[:3] for u,v in zip(x[head],y[head]))
    changes={i:[p,q] for i,(p,q) in enumerate(zip(x_map[head],y_map[head])) if p!=q}
    cross={i for i,z in changes.items() if 'C' in z}
    affected={i for i,u in enumerate(x[head]) if cross.intersection(struct.unpack("<6i",u[1]))}
    outputs={i for i,(u,v) in enumerate(zip(x[head],y[head])) if u[-1]!=v[-1]}
    result.update(devices=changes,different_device=sorted(cross),affected=len(affected),outputs=len(outputs),
                  unaffected_changed=sorted(outputs-affected),affected_equal=sorted(affected-outputs))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("runs",nargs=2,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    result=difference(*args.runs)
    with args.out.open('x') as f:json.dump(result,f,indent=2)
    print({k:(len(v) if isinstance(v,(list,dict)) else v) for k,v in result.items()})
