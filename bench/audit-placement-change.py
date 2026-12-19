"""比较第一个不一致层，找出路由集合恰好覆盖全部差异行的专家。"""
import argparse,itertools,json,runpy,struct
from pathlib import Path
from collections import defaultdict

base=Path(__file__).resolve().parent
audit=runpy.run_path(str(base/'audit-paired.py'))
parse=audit["parse"]
def examine(d):
    raw,counts=audit["routes"](d)
    log=(d/'server.log').read_text(errors='replace')
    setup,request=log.split('| new prompt,')
    probes=parse(setup,"[ssd_prefill_union]")
    assert [(int(x['layer']),int(x['rows'])) for x in probes]==counts[:len(probes)]
    for pr in probes:
        del raw[int(pr['layer'])][:int(pr['rows'])]
    by_layer={int(p['layer']):p for p in parse(request,"[ssd_cpu_prefill_sources]")}
    assert len(by_layer)==len(counts)-len(probes)==40
    return raw,by_layer

def compare(d1,d2):
    a,sa=examine(d1)
    b,sb=examine(d2)
    layer=next(i for i in range(40) if a[i]!=b[i])
    x,y=a[layer],b[layer]
    assert len(x)==len(y) and all(r[:3]==s[:3] for r,s in zip(x,y))
    changed={i for i,(r,s) in enumerate(zip(x,y)) if r[-1]!=s[-1]}
    cover=defaultdict(set)
    for i,r in enumerate(x):
        for expert in struct.unpack('<6i',r[1]):
            cover[expert].add(i)
    subset={e:v for e,v in cover.items() if v<=changed}
    pairs=[(e,f,len(subset[e]),len(subset[f])) for e,f in itertools.combinations(subset,2)
           if (subset[e]|subset[f])==changed and not (subset[e]&subset[f])]
    order=sorted(cover,key=lambda k:-len(cover[k]))
    lanes=[]
    for item in (sa[layer],sb[layer]):
        n=sum(int(item[p+'_experts']) for p in ('vram','ram_gpu','ssd_gpu'))
        tokens=sum(int(item[p+'_routes']) for p in ('vram','ram_gpu','ssd_gpu'))
        lanes.append(dict(experts=n,routes=tokens,count_by_frequency=sum(len(cover[e]) for e in order[:n])))
    return dict(runs=[d1.name,d2.name],layer=layer,changed=sorted(changed),experts=len(cover),
                subset={k:sorted(v) for k,v in subset.items()},covers=pairs,lanes=lanes)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('a',type=Path)
    p.add_argument('b',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    d=compare(args.a,args.b)
    print(d['layer'],len(d['changed']),d['covers'],d['lanes'])
    with args.out.open('x') as f:json.dump(d,f,indent=2)
