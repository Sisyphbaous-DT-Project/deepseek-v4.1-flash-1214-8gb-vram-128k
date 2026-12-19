"""Numerical service model, no runtime or model-file access. SI seconds and bytes."""
from pathlib import Path
from functools import lru_cache as cache0
from math import ceil,floor
import sys,csv,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'simulations'))
from model import Model,union,Gi,GB
cache=cache0(None)
# expert, dense, attention (GMAC/s), large and small reads (GB/s), packets per fence, gap yield
PROF={'low':(270,650,350,2.15,.075,2,.40),'mid':(850,1550,1100,2.85,.117,3,.70),'high':(1700,2600,2300,3.10,.135,6,.85),'io':(850,1550,1100,1.65,.065,3,.45),'unideal':(850,1550,1100,2.85,.117,2,.25)}
# 32 pages per indivisible service batch, both table streams rounded up per 2048 positions.
def quantum(profile):return 32*4096/GB/PROF[profile][4]
def ple_cost(G,profile,hit=.15):
    assert G%2048==0
    return (G//2048)*ceil(2048*24*4224*(1-hit)/(32*4096))*quantum(profile)
@cache
def model(tag,U=512):return Model(layout=tag,batch=U,ubatch=U)
@cache
def unique(b):return min(384,max(6,round(sum(union(384,6,.6,.08,b)))))

def pipeline(ds,ps,gs,H=2,V=2):
    assert H>=1 and V>=1 and len(ds)==len(gs)==len(ps)>0
    r=p=k=0.;P=[0.]*H;K=[0.]*V;gaps=[]
    for j,(d,t,g) in enumerate(zip(ds,ps,gs)):
        if d:
            start=max(r,P[j%H]);gaps.append(start-r);r=start+d
        # A resident packet bypasses disk, may wait for a free host copy slot.
        p=max(r,p,K[j%V])+t;k=max(p,k)+g
        P[j%H]=p;K[j%V]=k
    gaps.append(k-r)
    return k,tuple(gaps)

def window(t,profile):
    q=quantum(profile)
    return q*floor(max(0.,PROF[profile][-1]*(t-.001))/q)

@cache
def counts(b,u,order,pack):
    assert order in ('balance','flat','coldfirst','hotfirst') and 6<=u<=min(384,6*b)
    probs=[1. if order=='flat' else (j+1)**(-.60) for j in range(u)]
    raw=[1+(6*b-u)*x/sum(probs) for x in probs]
    if max(raw)>b:raw=[6*b/u]*u
    loads=list(map(floor,raw));rem=6*b-sum(loads)
    for j in sorted(range(u),key=lambda j:loads[j]-raw[j])[:rem]:loads[j]+=1
    loads.sort(reverse=order!='coldfirst')
    if order=='balance':
        widths=[min(pack,u-j) for j in range(0,u,pack)];bins=[[] for _ in widths]
        for x in loads:
            t=min((t for t,z in enumerate(bins) if len(z)<widths[t]),key=lambda t:sum(bins[t]));bins[t].append(x)
        loads=sum(bins,[])
    # Feasible incidence by consecutive assignment of occurrences modulo b. No expert repeats in a row.
    assert sum(loads)==6*b and 1<=min(loads)<=max(loads)<=b
    return tuple(loads)

@cache
def packets(tag,i,b,bankhot,prof,pack,order,H,V):
    a=model(tag);s=a.rows[i][0];rate,_,_,bw,_,fence,_=PROF[prof]
    u=384 if i<20 else unique(b)
    widths=[min(pack,u-j) for j in range(0,u,pack)];loads=counts(b,u,order,pack)
    ds=[];ps=[];gs=[]
    for j,w in enumerate(widths):
        calls=sum(loads[j*pack:j*pack+w]);service=rate*min(1,.30+.70*min(1,(calls/w)/16))
        ds.append(0 if bankhot else w*s*1.002/GB/bw)
        ps.append(w*s/GB/12.4)
        gs.append(max(a.ew*calls/GB/service,(w*s+calls*3*5120*4)/GB/155))
    # Explicit drain after each group of packets. Only the gaps on that schedule are usable.
    base=pipeline(ds,ps,gs,H,V)[0];end=0.;gaps=[]
    for j in range(0,len(ds),fence):
        sl=slice(j,j+fence);duration,part=pipeline(ds[sl],ps[sl],gs[sl],H,V)
        end+=duration;gaps.extend(part)
    assert abs(sum(gaps)+sum(ds)-end)<1e-7 and end>=base-1e-7
    return end,sum(ds),sum(ps),sum(gs),sum(window(t,prof) for t in gaps),end-base,u*s

@cache
def budget(tag,N,U,B,G,pack,H,V,duplicate,kvfit,tail):
    a=model(tag,U);c=N+1024;mem=a.budget(c);kv=mem['kv_MiB']*2**20
    # An alternative, independent per-ratio KV allocation, unchanged F16. No shrinkage of score scratch.
    if kvfit:kv-=3*((c+255)//256*256-(c//2+255)//256*256)*640*2
    scratch=mem['workspace_each_MiB']*2**20;slot=pack*max(x[0] for x in a.rows)
    # 4 HC, normalized input, six rank outputs, shared path and one temporary vector. Keep a 2560-row one-shot tail.
    active=max(B,min(2560,tail));act=active*((13+4*duplicate)*5120*4+72+96+192+512*4+2048*4)
    stage=max(a.out,max(x[1] for x in a.rows));v=.70+(kv+scratch+V*slot+stage+act+U*24*256*4)/Gi
    bank=384*max(x[0] for x in a.rows[:20]) if G>B else 0
    # One in-place host boundary per slab plus persisted index results, two compact PLE slabs and a guarded IO pool.
    hostact=G*(81936+2048+128) if G>B else 0
    keep=tail*81936;hd=a.emb+a.dense
    h=2.30+(hd+H*slot+bank+hostact+keep+2*G*48*144+64*2**20)/Gi
    # Release expert, activation and PLE buffers before migration.
    switch=2.55+(hd+kv+stage)/Gi
    return v,h,switch,act/Gi,kv/Gi

@cache
def decoder(tag,N):
    # Do not inherit per-ratio savings for decode. Includes its own graph at U=128.
    a=Model(layout=tag,prompt=N,context=N+1024,ngl=21,batch=128,ubatch=128,ram_cache=8,concat=0)
    d=a.step(N+512);w=a.mem
    return (w['fit'],w['vram_GiB'],w['ram_GiB'],w['ram_cache_GiB'],d['tps'],d['hit'],1+(w['dense_vram_GiB']*Gi+w['gpu_kv_MiB']*2**20)/GB/12.4+w['kv_MiB']*2**20/GB/11.5)

def case(N,tag='u',B=4096,G=None,U=512,profile='mid',pack=8,order='balance',H=2,V=2,shape='triangle',fill=True,duplicate=False,kvfit=False,plehit=.15,fragment=None):
    G=G or B
    assert N>=G>=B>=U and G%B==B%U==0 and N+1024<=1048576 and 0<=plehit<=1
    assert (fragment is None and N%G==0) or (fragment is not None and 0<=fragment<=N-G)
    assert shape in ('rectangle','triangle') and tag in ('u','m')
    _,dense,att,_,_,_,_=PROF[profile];a=model(tag,U)
    tail=min(N,2547 if shape=='triangle' else 2560)
    v,h,sw,act,kv=budget(tag,N,U,B,G,pack,H,V,duplicate,kvfit,tail)
    dok,dv,dh,keep,tps,hit,switch=decoder(tag,N)
    ppfit=v<=4.95 and max(h,sw)<=15;fit=ppfit and dok and dh<=15.00001 and dv<=4.95
    out=dict(N=N,tag=tag,B=B,G=G,U=U,profile=profile,pack=pack,order=order,H=H,V=V,shape=shape,fill=fill,duplicate=duplicate,kvfit=kvfit,plehit=plehit,ppfit=ppfit,fit=fit,ppVRAM=v,ppRAM=h,switchRAM=sw,act=act,kv=kv,dVRAM=dv,dRAM=dh,cache=keep)
    assert B>=2048 and B%2048==0 and pack>0 and H>=1 and V>=1
    psec=ple_cost(G,profile,plehit)
    # slot 2g and 2g+1 are due before layers 1 and 14 of slab g. Never store more than the current and next slab.
    count=N//G;pending=[psec]*(2*count);head=0;stop=0
    seconds=wait=read=upload=download=gpu=lost=expert=pcie_weight=slack=0.;rows=0
    def slacktime(t):
        nonlocal head,slack
        slack+=t
        if not fill:return
        while head<stop and t>0:
            delta=min(t,pending[head]);pending[head]-=delta;t-=delta
            if pending[head]<1e-10:head+=1
    def deadline(j):
        nonlocal head,seconds,wait
        if head<=j:
            assert head==j
            wait+=pending[j];seconds+=pending[j];pending[j]=0;head+=1
    def one(i,start,b,raw,bankhot=False):
        nonlocal seconds,read,upload,download,gpu,lost,expert,pcie_weight,rows
        s,d,n,_=a.rows[i];mean=start+(b+1)/2;sub=ceil(b/U)
        idx=(mean/2 if i<20 else mean) if i in (2,8,14,20,24,28,32,36) else 0
        # Full-domain scoring to avoid granting gather gains. Conservative visible-length envelope for sparse rows.
        mac=(2*64*512*(128+(min(512,mean/(2 if i<20 else 1)) if i>=2 else 0))+idx*128*32)*b
        traffic=32*5120*4*b+640*1024*b+idx*256*sub+d
        dk=max((n*b/dense+mac/att)/GB,traffic/GB/155)+max(0,raw-b)*512*5120/GB/dense
        ple=(24*144*b if i in (1,14) else 0);tok=(a.emb/129280*b if i==0 else 0)
        hc=(81936+2048+128)*b if G>B and i<20 else 0
        dc=(d+hc+ple+tok)/12.4/GB;back=hc/11.5/GB
        seconds+=dk+dc+back+.00032*sub;upload+=dc;download+=back;gpu+=dk;rows+=b
        slacktime(window(dc+dk,profile))
        wall,io,ep,ec,gap,pen,compressed=packets(tag,i,b,bankhot,profile,pack,order,H,V)
        seconds+=wall;read+=io;upload+=ep;gpu+=ec;lost+=pen;expert+=0 if bankhot else compressed*1.002;pcie_weight+=compressed
        slacktime(gap);slacktime(window(back,profile))
    for g in range(count):
        stop=min(2*g+4,2*count);pos=g*G if fragment is None else fragment
        for i in range(20):
            if i==1:
                i1=slack;deadline(2*g)
            if i==14:
                i2=slack;deadline(2*g+1)
            for j in range(G//B):one(i,pos+j*B,B,B,j>0)
        # Full shared projection outside the tail, charged once. Tail projection paid in layer 20.
        z=max(0,min(G,N-tail-pos));cost=z*1e7/dense/GB;copy=.02/12.4 if z else 0.
        if G>B:copy+=z*81936/GB/12.4  # reload all spilled, non-tail HC inputs for owner 20
        seconds+=cost+copy+.004*ceil(G/U);gpu+=cost;upload+=copy;slacktime(window(cost+copy,profile))
        if fragment is not None:
            return dict(c=seconds-wait,q=psec,i1=i1,i2=i2,I=slack,bytes=expert,ppRAM=h,ppVRAM=v,fit=fit)
    assert head==2*count and max(pending)<1e-9
    first=min(N,2420) if shape=='triangle' else tail
    assert (N-tail)+(tail-first)+first==N and 0<=tail-first<=127
    # Boundary-only rows still produce C1 main and index. Reuse layer 20 staged weights.
    bridge=(tail-first)*1e7/dense/GB;gpu+=bridge;seconds+=bridge
    for j in range(20):
        b=min(N,1 if j==19 else 134+(18-j)*127) if shape=='triangle' else tail
        raw=min(N,134+(19-j)*127) if shape=='triangle' else tail
        one(20+j,N-b,b,raw)
    writes=(20*N+sum(min(N,134+(19-j)*127) if shape=='triangle' else tail for j in range(20)))*1024+N*3200
    extra=writes/GB/155+max(a.out/155,a.h['parameters']['output']/240)/GB
    hup=(tail*81936+a.out)/GB/12.4;hdown=(tail*81936+129280*4)/GB/11.5
    gpu+=extra;upload+=hup;download+=hdown;seconds+=extra+hup+hdown+.010+.004*ceil(tail/U)
    ple_s=2*count*psec;floor_s=max(gpu,upload+download,read+ple_s)
    assert seconds>=floor_s-1e-6 and wait>=0 and ple_s-wait<=slack+1e-5
    load=6+(a.dense+a.emb)/3.15/GB
    warm=32*a.ex/64/GB*hit/2.85
    switch+=max(0,kv*Gi-model(tag,128).budget(N+1024)['kv_MiB']*2**20)/GB/11.5
    return out|dict(rows=rows,expert_GB=expert/GB,weightH2D_GB=pcie_weight/GB,disk_s=read+ple_s,ple_s=ple_s,ple_wait=wait,hide=ple_s-wait,gpu_s=gpu,h2d_s=upload,d2h_s=download,fence_s=lost,floor_s=floor_s,raw_s=seconds,pp_s=seconds if ppfit else None,pp_tps=N/seconds if ppfit else None,cold_ttft=seconds+load if fit else None,decode=tps if fit else None,task=seconds+load+switch+warm+1023/tps if fit else None)

def save(file,rs):
    with (D/(file+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
