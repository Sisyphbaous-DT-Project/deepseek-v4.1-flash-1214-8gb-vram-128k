"""Sensitivity and fixed-inventory regret under unknown fence spacing. Numerical policy study only."""
from reuse import *

def test():
    for n in range(1,9):
        g=[2.0+i*.1 for i in range(n)]
        for mask in range(1<<n):same(delay(g,mask,1.),sum(g)+(1-(mask&1)))
    # counterexample: shorter GPU jobs than a copy, later misses matter.
    assert delay([.2]*3,1,1)>sum([.2]*3)

def cover(fences,K):
    # Independent limit on benefit of not knowing the fence width, in fully compute-bound warm packets.
    # State = counts of covered barriers, clamped to K and the number of barriers in the stream.
    target=[min(ceil(48/f),K) for f in fences];states={(0,(0,)*len(fences)):()}
    for j in range(48):
        ns=states.copy()
        for (k,x),idx in states.items():
            if k>=K:continue
            y=tuple(b+int(j%f==0) for f,b in zip(fences,x))
            ns.setdefault((k+1,y),idx+(j,))
        states=ns
    val,idx,y=min((max(a-b for a,b in zip(target,x)),idx,x) for (k,x),idx in states.items() if k==K)
    return val,idx,y,target
if __name__=='__main__':
    test();rs=[]
    for f in (1,2,3,4,6,8,12,24,48):
        name='each%d'%f;PROF[name]=PROF['mid'][:5]+(f,.70)
        for b,g,k in [(4096,4096,0),(8192,8192,0),(4096,16384,0),(4096,16384,8),(4096,16384,16),(4096,32768,8)]:
            z=case(131072,B=b,G=g,profile=name,duplicate=b==4096)
            r=trial(131072,b,g,k,'entry',profile=name,duplicate=b==4096) if k else None
            rs.append(dict(f=f,B=b,G=g,K=k,fit=r['fit'] if r else z['fit'],s=r['seconds'] if r else z['raw_s'],base=z['raw_s'],gain=r['saved_s'] if r else 0,gpu=r['vram'] if r else z['ppVRAM'],ram=z['ppRAM'],io=z['disk_s'],gpu_s=z['gpu_s']))
        print(f,[round(r['s'],2) for r in rs[-6:]])
    save('fences',rs);fences=(2,3,4,6,8,12)
    regret=[]
    for k in (4,8,12):
        val,idx,y,target=cover(fences,k);print(k,val,idx,y,target)
        regret.append(dict(k=k,worst_missed=val,pack_indices=idx,widths=fences,benefit=y,oracle=target))
    save('regret',regret)
