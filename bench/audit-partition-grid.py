"""按原始路由文件枚举候选上限下的合法相邻分组。"""
from pathlib import Path
import argparse
import runpy,struct,json
read=runpy.run_path(str(Path(__file__).with_name('audit-paired.py')))['routes']
def grid(path, caps):
 rows,counts=read(path)
 start=path.joinpath("server.log").read_text(errors="replace").split("| new prompt,")[0]
 nprobe=start.count("[ssd_prefill_union]")
 assert nprobe==80 and [layer for layer,n in counts[:nprobe]]==list(range(40))*2
 for layer,n in counts[:nprobe]:
    assert n==1
    del rows[layer][:n]
 table=[]
 for cap in caps:
    stats=dict(cap=cap,rows=len(rows[0]),calls=0,native=0,merged=0,partition=0,split_layers=0,exceeded=0)
    for layer,rs in rows.items():
        edges=[0]+sorted(range(len(rs),0,-512))
        bits=[{e for r in rs[a:b] for e in struct.unpack('<6i',r[1])} for a,b in zip(edges,edges[1:])]
        sizes={(a,b):len(set().union(*bits[a:b])) for a in range(len(bits)) for b in range(a+1,len(edges))}
        valid=[]
        for mask in range(1<<(len(bits)-1)):
            cuts=[0]+[i for i in range(1,len(bits)) if mask & (1<<(i-1))]+[len(bits)]
            spans=list(zip(cuts,cuts[1:]))
            if all(j==i+1 or sizes[i,j]<=cap for i,j in spans):
                valid.append((sum(sizes[i,j] for i,j in spans),len(spans)))
        cost,n=min(valid)
        stats['native']+=sum(map(len,bits))
        stats['merged']+=sizes[0,len(bits)]
        stats['partition']+=cost
        stats['calls']+=n
        stats['split_layers']+=int(n>1)
        stats['exceeded']+=sum(len(x)>cap for x in bits)
    table.append(stats)
    print(*stats.values())
 return table
if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument('runs',nargs='+',type=Path)
 parser.add_argument('--out',required=True,type=Path)
 args=parser.parse_args()
 result={p.name[-6:]:grid(p,[160,192,224,256,288,320,384]) for p in args.runs}
 with args.out.open('x') as f:json.dump(result,f,indent=2)
