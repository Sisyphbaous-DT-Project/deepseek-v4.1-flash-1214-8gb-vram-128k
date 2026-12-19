"""Single-stream post-route stage ordering + miss-count ambiguity. No inference."""
from schedule import *
from math import comb

@cache
def base(tag,N,bw,eff):
    a=Model(layout=tag,prompt=N,context=N+1024,ngl=21,batch=128,ubatch=128,ram_cache=8,concat=0,cpu_eff=eff,ssd_random=bw)
    d=a.step(N+512,trace=True);assert abs(a.ssd-bw)<1e-10 and a.mem['fit']
    # Remove previous expert critical path; retain dense + attention, sync, activation round trips, head and PLE.
    non=d['dense_s']+d['router_s']+d['attn_s']+d['sync_s']+d['pcie_s']+d['ple_s']
    return a,non,d['hit']

@cache
def optimize(m,rr,cc):
    # m interchangeable misses. GU before down, one serialized SSD and one CPU work pool, FIFO by packet release.
    ra,rb=rr;ca,cb=cc
    states={(0,0):((6-m)*(ca+cb),'')}
    for j in range(m+1):
        for k in range(j+1):
            if j==k==0:continue
            r=j*ra+k*rb;choices=[]
            for x,c,code in [((j-1,k),ca,'A'),((j,k-1),cb,'B')]:
                if x in states:
                    f,path=states[x];choices.append((max(f,r)+c,path+code))
            states[j,k]=min(choices)
    return states[m,m]

def envelope(cost,h):
    # Exact lower/upper E[cost(M)] given E[M]=6*(1-h), no IID assumption.
    u=6*(1-h);xs=[]
    for i in range(7):
        for j in range(i+1,7):
            if i<=u<=j:xs.append(((j-u)*cost[i]+(u-i)*cost[j])/(j-i))
    iid=sum(comb(6,j)*(1-h)**j*h**(6-j)*cost[j] for j in range(7))
    assert min(xs)-1e-9<=iid<=max(xs)+1e-9
    return min(xs),iid,max(xs)

def whole_cost(m,w,c):
    return max([6*c]+[j*w+(m-j+1)*c for j in range(1,m+1)])

@cache
def cost(tag,N,bw,eff,us,mode,per_layer=False):
    a,non,prior=base(tag,N,bw,eff);allm=[non]*7;layer_costs=[]
    for i,(s,_,_,rate) in enumerate(a.rows):
        layout=a.h['layers'][i];frac=layout['down']/s
        dot=[1/a.c.cpu_dot.get(layout[r+'_q'],a.c.cpu_dot['other']) for r in ('gate','up','down')]
        t1,t2=[x*5120*2304/(GB*eff) for x in (dot[0]+dot[1],dot[2])]
        w=s*1.002/(GB*bw);cpu=t1+t2
        assert abs(cpu-a.ew/(rate*GB*eff))<1e-10
        layer=[]
        for m in range(7):
            if mode=='floor':z=max(6*cpu,m*w)
            elif mode=='whole':z=whole_cost(m,w,cpu)
            elif mode=='serial':z=6*cpu+m*w
            else:
                rr=(w*(1-frac),w*frac);cc=(t1,t2)
                split,path=optimize(m,rr,cc)
                if mode=='last':
                    # Pay the extra issue cost once. Cache hits go first, then m-1 whole jobs, only the last has two releases.
                    if not m:z=6*cpu
                    else:
                        t=(6-m)*cpu
                        for j in range(1,m):t=max(t,j*w)+cpu
                        gu=max(t,(m-1)*w+rr[0])+t1
                        last=max(gu,m*w)+t2
                        if w>=cpu+t1 and rr[1]>=t1:
                            assert abs(last-max(6*cpu,m*w+t2))<1e-10 and abs(last-split)<1e-10
                        z=min(last+us*1e-6,whole_cost(m,w,cpu))
                elif mode=='split':z=split+us*1e-6*m
                elif mode=='adaptive':z=min(split+us*1e-6*m,whole_cost(m,w,cpu))
                else:raise ValueError(mode)
            allm[m]+=z;layer.append(z)
        layer_costs.append(tuple(layer))
    assert all(allm[i+1]>=allm[i]-1e-10 for i in range(6))
    return tuple(layer_costs) if per_layer else tuple(allm)

def decode(tag='u',N=131072,bw=2.85,h=None,eff=.79,us=0,mode='adaptive'):
    a,non,prior=base(tag,N,bw,eff);h=prior if h is None else h
    co=cost(tag,N,bw,eff,us,mode);fast,mid,slow=envelope(co,h)
    def needed(target):
        if co[0]>1/target:return None
        lo=0;hi=1
        for _ in range(40):
            x=(lo+hi)/2
            if envelope(co,x)[1]>1/target:lo=x
            else:hi=x
        return hi
    return dict(tag=tag,N=N,bw=bw,h=h,eff=eff,us=us,mode=mode,non=non,cpu6=co[0]-non,expertGB=a.ex/64*(1-h)*1.002/GB,mean_s=mid,fast=1/fast,iid=1/mid,slow=1/slow,need2=needed(2),need3=needed(3),need5=needed(5))

if __name__=='__main__':
    rows=[]
    for tag,N,bw in itertools.product(('u','m'),(65536,131072,262144),(2.15,2.85,3.10)):
        if not Model(layout=tag,context=N+1024,batch=128,ubatch=128,concat=0).mem['fit']:continue
        for h,(mode,us) in itertools.product((None,0,.25,.4,.55,.7,.8,.9,1),[('serial',0),('floor',0),('whole',0),('split',0),('adaptive',50),('adaptive',200),('adaptive',500),('last',50),('last',200),('last',500)]):
            rows.append(decode(tag,N,bw,h,.79,us,mode))
    save('decode',rows);print('decode',len(rows))
    for mode,us in [('whole',0),('split',0),('adaptive',50),('adaptive',200),('adaptive',500),('floor',0)]:print(decode(mode=mode,us=us))
