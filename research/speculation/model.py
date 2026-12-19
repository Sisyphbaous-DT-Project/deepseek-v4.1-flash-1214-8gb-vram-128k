"""Speculative service accounting. No network, weight or engine access. Times in seconds."""
from pathlib import Path
import itertools,math,sys,csv,importlib.util
from functools import lru_cache
from math import comb,ceil
D=Path(__file__).resolve().parent
source=importlib.util.spec_from_file_location('previous_cost',D.parent/'simulations/model.py');old=importlib.util.module_from_spec(source);source.loader.exec_module(old)
GB=10**9;Gi=2**30;Mi=2**20;cache=lru_cache(None)
# (dense resident B, routed B, expert B) issuer report or mathematical approximation
MRE=9123840
DRAFT={'AR':(0,0,0),'lookup':(0,0,0),'MRE':(630700000,MRE*384,MRE),'XS2':(4251725568-384*MRE,MRE*384,MRE),'stock':(1281600000,384*18800640,18800640),'hyp1':(630700000,384*4976640,4976640)}
@cache
def target(n,tag):
    return old.Model(layout='u' if tag=='stc_proxy' else tag,prompt=n,context=n+1024,ubatch=128,batch=128,ngl=21,ram_cache=8,concat=0,expert_bpw=1.125 if tag=='stc_proxy' else 0)

@cache
def placement(n,tag,kind,host,slots=0,extra=192):
    m=target(n,tag);d,x,w=DRAFT[kind];vm=m.mem['vram_GiB']*Gi;rh=(m.mem['ram_GiB']-m.mem['ram_cache_GiB'])*Gi
    if kind in ('AR','lookup'):assert slots==0 and host==0
    assert slots in (0,24,48,72,108) and 0<=host<=1
    graph=(extra if d else 32 if kind=='lookup' else 0)*Mi
    # Slab of whole dense layers migrated to host, retaining the largest as a GPU staging slot.
    want=vm+d+slots*w+graph;move=stage=0;count=0
    for _,size,_,_ in reversed(m.rows[20:]):
        if want-move+stage<=4.95*Gi:break
        move+=size;stage=max(stage,size);count+=1
    v=(want-move+stage)/Gi
    hs=math.floor(host*(384-slots)) if d else 0
    hard=(rh+move+hs*w+(128 if d else 32 if kind=='lookup' else 0)*Mi)/Gi
    keep=min(8,15-hard);ok=keep>=0 and v<=4.95 and n+1024<=1048576
    frac=max(0,keep)*Gi*.93/m.ex
    vec=old.routing(384,6,.60);hit=.8*old.mass(vec,frac)/6+.2*frac
    return dict(fit=ok,vram=v,host_fixed=hard,ram=hard+max(0,keep),cache=keep,moved=count,stage_MB=stage/1e6,upload_s=move/GB/12.4,hit=hit,slots=slots,host_slots=hs,draft_ram=hs*w/Gi,draft_v=(d+slots*w)/Gi)

@cache
def nonexpert(n,tag,b):
    a=target(n,tag);d=a.step(n+512,b=b,verify=True)
    return sum(d[k] for k in ('dense_s','router_s','attn_s','sync_s','pcie_s','ple_s'))

def bprob(n,p):return [comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1)]
@cache
def dist(b,h,r):
    # Six independent lanes per layer. Probability r copies the last identity. A fresh cold draw is always new within this group.
    state={(0,0):h,(1,1):1-h}
    for _ in range(b-1):
        tmp={}
        for (cold,k),p in state.items():
            for key,f in [((cold,k),r),((0,k),(1-r)*h),((1,k+1),(1-r)*(1-h))]:tmp[key]=tmp.get(key,0)+p*f
        state=tmp
    lane=[sum(p for (_,j),p in state.items()if j==i) for i in range(b+1)];poly=[1.]
    for _ in range(6):
        z=[0.]*(len(poly)+b)
        for i,x in enumerate(poly):
            for j,y in enumerate(lane):z[i+j]+=x*y
        poly=z
    assert abs(sum(poly)-1)<1e-8 and abs(sum(j*p for j,p in enumerate(poly))-6*(1-h)*(1+(b-1)*(1-r)))<1e-7
    return tuple(poly)

@cache
def kernel(n,tag,b,bw,execution):
    a=target(n,tag);costs=[]
    for k in range(6*b+1):
        z=0.
        for l,(s,_,_,rate) in enumerate(a.rows):
            lay=a.h['layers'][l];mac=a.ew/GB
            c=mac/(.79*rate);down=mac/3/(.79*a.c.cpu_dot.get(lay['down_q'],a.c.cpu_dot['other']))
            if tag=='stc_proxy':down=c/3
            # Reuse an activation-batch kernel only in accelerated scenarios. Same execution profile applied to plain AR.
            if execution=='cpu':service=6*b*c;last=down;delta=.00005
            elif execution=='fastcpu':service=6*b*c/(1+.65*(1-1/b));last=down;delta=.00005
            elif execution=='gpu':
                # Optimistic accelerator: every target weight used this segment is uploaded once, no VRAM hot slots.
                service=6*b*mac/(470 if b>=3 else 250);last=mac/(470 if b>=3 else 250);delta=0
            else:raise ValueError(execution)
            w=s*1.002/GB/bw
            if execution=='gpu':
                # full weight copy volume overestimated as 6*b; queue fill accounts for at least one transfer.
                z+=max(service,6*b*s/GB/12.4,k*w)+s/GB/12.4+last
            elif b==1:
                whole=max([6*c]+[j*w+(k-j+1)*c for j in range(1,k+1)])
                if not k:z+=6*c;continue
                before=(6-k)*c
                for j in range(1,k):before=max(before,j*w)+c
                gu=max(before,k*w-w*lay['down']/lay['expert'])+c-down
                z+=min(whole,max(gu,k*w)+down+delta)
            else:
                # grouped last completion proxy: 1..b calls may use the final cold expert. Distribute remaining repeats over keys.
                # Count every call even on repeated or hot experts. Full pooling is optimistic wrt release-time bubbles.
                tail=max(1,b-(b-1)*min(1,k/(6*b)))
                z+=max(service,k*w+last*tail+(delta if k else 0))
        costs.append(z)
    return tuple(costs)

@cache
def segment(n,tag,b,bw,execution,h,r):
    m=target(n,tag);p=dist(b,h,r);co=kernel(n,tag,b,bw,execution)
    d=m.ex/64*1.002/GB*(1-h)*(1+(b-1)*(1-r))
    other=nonexpert(n,tag,b);z=sum(x*y for x,y in zip(p,co))
    assert z>=d/bw-1e-8
    return z+other,d,other

@cache
def draft(kind,slots,host_slots,bw,hot,slow):
    if kind=='AR':return 0.,0.
    if kind=='lookup':return .002,0.
    d,x,w=DRAFT[kind];assert hot in ('uniform','skew')
    ps=old.routing(128,3,0 if hot=='uniform' else .65)
    u=[1-(1-p)**5 for p in ps];lv=old.mass(u,slots/384)*3;lh=old.mass(u,(slots+host_slots)/384)*3
    allu=3*sum(u);assert 9<=allu<=45
    ssd=(allu-lh)*w*1.002/GB
    # Five positions, 45 routed calls; all non-VRAM experts use CPU. Hot compute uses call mass, not unique count.
    gc=old.mass(ps,slots/384)/3;dcpu=45*35389440/GB/(65 if kind!='hyp1' else 32)*(1-gc)
    dgpu=45*35389440/GB/300*gc
    common=(7.7395008-1.5925248+5*.08650752)/500 # conservative six feature rows; MAC in billions
    dense=max(common,(d+542976000)/GB/155)
    # Serial pricing, no free cross-model overlap or free head. Travel and small launches included as an additive proxy.
    return ssd/bw+slow*(dense+dcpu+dgpu+.012),ssd

@cache
def parts(k):
    # k is total number of target rows, including anchor. All 2^(k-1) consecutive partitions.
    if k==0:return ((),)
    return tuple((i,)+p for i in range(1,k+1) for p in parts(k-i))

def cycle(n=131072,tag='u',kind='MRE',host=0,slots=0,profile='cpu',bw=2.85,h=None,r=.30,a=.80,hot='skew',slow=1.,extra=192):
    q=placement(n,tag,kind,host,slots,extra)
    if not q['fit']:return []
    if h is None:h=q['hit']
    assert 0<=h<=1 and 0<=r<=1
    probs=(a,)*5 if isinstance(a,(int,float)) else tuple(a);assert len(probs)==5 and all(0<=x<=1 for x in probs)
    survival=[1.]
    for p in probs:survival.append(survival[-1]*p)
    T,D0=draft(kind,slots,q['host_slots'],bw,hot,slow);ans=[]
    costs=[None]+[segment(n,tag,b,bw,profile,h,r) for b in range(1,7)]
    for rows in ([1] if kind=='AR' else range(2,7)):
        Y=sum(survival[:rows])
        for chunks in parts(rows):
            sec=T;io=D0;calls=overhead=0.;at=0
            for b in chunks:
                v,x,non=costs[b];p=survival[at]
                sec+=p*(v+q['upload_s']+(.003 if at else 0));io+=p*x;calls+=p*b;overhead+=p*non
                at+=b
            waste=max(0.,calls-Y);rollback=.006*(1-survival[rows-1])+.003*waste if rows>1 else 0
            sec+=rollback
            assert calls+1e-7>=Y and sec>=io/bw-1e-8
            ans.append(dict(N=n,tag=tag,kind=kind,host=host,profile=profile,bw=bw,h=h,r=r,a=str(a),hot=hot,slow=slow,extra=extra,**q,k=rows-1,plan='+'.join(map(str,chunks)),Y=Y,verify_rows=calls,waste=waste,rollback=rollback,draft_s=T,draft_GB=D0,io_per_tok=io/Y,non_s=overhead,sec=sec,tps=Y/sec))
    return ans

def winner(**kw):
    rows=cycle(**kw)
    if not rows:raise ValueError('Capacity gate failed for '+str(kw))
    return max(rows,key=lambda r:r['tps'])
def save(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
