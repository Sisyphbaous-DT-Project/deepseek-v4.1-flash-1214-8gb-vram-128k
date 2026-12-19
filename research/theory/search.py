"""Offline numerical experiments: segment composition, finite-credit optimization, ablations."""
from schedule import *
from dataclasses import dataclass
from itertools import groupby

@cache
def slab(N,tag,p,B,G,profile,dup,U,pack,kvfit):
    return case(N,tag,B,G,U,profile,pack,duplicate=dup,kvfit=kvfit,fragment=p,fill=False)

@cache
def suffix(N,tag,profile,dup,U,pack,kvfit):
    b=2048;args=dict(N=N,tag=tag,B=b,G=b,U=U,profile=profile,duplicate=dup,kvfit=kvfit,pack=pack,fill=False)
    full=case(**args);edges=[slab(N,tag,p,b,b,profile,dup,U,pack,kvfit) for p in range(0,N,b)]
    return full['raw_s']-full['ple_s']-sum(z['c'] for z in edges),full['expert_GB']-sum(z['bytes'] for z in edges)/GB

def transit(t,y,C,c,q,i1,i2,I):
    tt=c+max(t,y+max(q-i1,2*q-i2));return tt,max(tt-C,y+c+2*q-I)

def prune(options):
    best=float('inf');keep=[]
    for x in sorted(options,key=lambda x:(x[0],x[1])):
        if x[1]<best:
            keep.append(x);best=x[1]
    return keep

ACTIONS=[(b,g) for b in (2048,4096,8192) for g in (2048,4096,8192,16384,32768) if b<=g]

def plan(N,tag='u',profile='mid',dup=False,U=512,pack=8,kvfit=False,credit=4096,limit=15,fee=.01):
    # charge a flat fee per slab to both adaptive and fixed methods. One compact slab plus a bounded future credit pool.
    C=2*ple_cost(credit,profile)
    valid=[];fixed=[];stats={}
    def step(p,b,g,t,y):
        z=slab(N,tag,p,b,g,profile,dup,U,pack,kvfit)
        # Offline plan may have reserved slack on the preceding slab. Only its direct successor may claim it.
        return transit(t,max(y,t-2*z['q']),C,z['c']+fee,z['q'],z['i1'],z['i2'],z['I'])
    for b,g in ACTIONS:
        if g>N:continue
        r=slab(N,tag,0,b,g,profile,dup,U,pack,kvfit);h=r['ppRAM']+(credit-g)*48*144/Gi
        # unchanged decode and switch budget. limit is a cap on the PP phase only, never on the full engine.
        if not r['fit'] or h>limit:continue
        valid.append((b,g));stats[b,g]=(h,r['ppVRAM'])
        if N%g:continue  # Only the constant comparison requires every edge to tile N.
        t=y=0
        for p in range(0,N,g):t,y=step(p,b,g,t,y)
        fixed.append((t,b,g))
    if not fixed:return None
    table={0:[(0.,0.,())]};max_width=0;tested=0
    for p in range(0,N,2048):
        if p not in table:continue
        front=prune(table.pop(p));max_width=max(max_width,len(front))
        for b,g in valid:
            if p+g>N:continue
            for t,y,path in front:
                nt,ny=step(p,b,g,t,y);tested+=1
                table.setdefault(p+g,[]).append((nt,ny,path+((b,g),)))
    opt,yy,path=min(table[N]);f,fb,fg=min(fixed)
    assert opt<=f+1e-6
    # Independently replay deadlines by consuming credit and adding gaps in chronological order.
    x=elapsed=wait=traffic=p=0
    for b,g in path:
        z=slab(N,tag,p,b,g,profile,dup,U,pack,kvfit);elapsed+=z['c']+fee;prev=0;x=min(x,2*z['q'])
        for when in (z['i1'],z['i2']):
            x+=when-prev;prev=when;wait+=max(0,z['q']-x);x=max(0,x-z['q'])
        x=min(C,x+z['I']-prev);p+=g;traffic+=z['bytes']
    assert p==N and abs(elapsed+wait-opt)<1e-6 and abs(opt-yy-x)<1e-6
    tail,readtail=suffix(N,tag,profile,dup,U,pack,kvfit)
    label=' '.join('%dx%d/%d'%(len(list(group)),a//1024,b//1024) for (a,b),group in groupby(path))
    return dict(N=N,tag=tag,profile=profile,duplicate=dup,U=U,pack=pack,kvfit=kvfit,credit=credit,limit=limit,fee=fee,ss=opt+tail,fix=f+tail,saved=f-opt,fB=fb,fG=fg,schedule=label,wait=wait,GB=traffic/GB+readtail,host=max(stats[e][0] for e in path),gpu=max(stats[e][1] for e in path),actions=len(valid),max_width=max_width,tested=tested)

if __name__=='__main__':
    grid=[];ab=[];paths=[];stress=[]
    for N,tag,profile in itertools.product((65536,131072,262144),('u','m'),PROF):
        for (b,g),u,pack in itertools.product(ACTIONS,(128,512),(4,8)):
            grid.append(case(N,tag,b,g,u,profile,pack))
        for dup,credit in itertools.product((False,True),(0,4096,16384)):
            p=plan(N,tag,profile,dup,512,8,False,credit)
            if p:paths.append(p)
    for n,tag in itertools.product((65536,131072,262144,524288),('u','m')):
        for b,g in [(2048,2048),(4096,4096),(4096,16384),(4096,32768),(8192,8192),(8192,16384),(8192,32768)]:
            for opts in ({},{'fill':False},{'shape':'rectangle'},{'order':'hotfirst'},{'order':'coldfirst'},{'order':'flat'},{'H':1,'V':1},{'H':4,'V':3},{'duplicate':True},{'plehit':0},{'kvfit':True},{'U':128,'kvfit':True}):
                ab.append(case(n,tag,b,g,**opts))
    for n in (65536,131072):
        for profile in PROF:
            for dup,limit,kvfit in itertools.product((False,True),(10,13,15),(False,True)):
                p=plan(n,'u',profile,dup,512,8,kvfit,4096,limit)
                if p:stress.append(p)
    for name,rows in [('grid',grid),('ablation',ab),('variable',paths),('stress',stress)]:
        save(name,rows);print(name,len(rows),'fit',sum(r.get('fit',True) for r in rows))
    print('max improvement s',max(r['saved'] for r in paths+stress))
    for r in paths:
        if r['N']==131072 and r['profile']=='mid' and r['credit']==4096:print(r)
