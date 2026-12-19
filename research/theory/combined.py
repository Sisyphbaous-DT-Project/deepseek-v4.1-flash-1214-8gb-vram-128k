"""PP and decode in disjoint phases, with a single measured-by-assumption switch. No simultaneous residency credit."""
from reuse import trial
from decode import *

def score(n,t,pr,wide,k,fence,bw):
    prof=pr+str(fence);PROF[prof]=(*PROF[pr][:5],fence,PROF[pr][6])
    g=16384 if wide else 4096
    x=case(n,t,4096,g,512,prof,duplicate=True);a=model(t)
    pp=x['raw_s'];v=x['ppVRAM']
    if k:
        r=trial(n,4096,g,k,'entry',tag=t,profile=prof,duplicate=True)
        pp=r['seconds'];v=r['vram']
    assert x['fit'] and v<=4.95
    # Cool start charged at the original initialization rate. Assume 32 wholly cold steps, then the prior capacity proxy.
    load=6+(a.emb+a.dense)/GB/3.15
    b=base(t,n,bw,.79)[0];switch=decoder(t,n)[6]+max(0,x['kv']*Gi-b.mem['kv_MiB']*2**20)/GB/11.5
    d=decode(t,n,bw,mode='last',us=50);cold=decode(t,n,bw,mode='last',us=50,h=0)
    sec=pp+load+switch+32*cold['mean_s']+991*d['mean_s']
    return dict(tag=t,N=n,profile=pr,G=g,K=k,fence=fence,dbw=bw,vramp=v,ramp=x['ppRAM'],peakVRAM=max(v,x['dVRAM']),peakRAM=max(x['ppRAM'],x['dRAM'],x['switchRAM']),pp_s=pp,pp_tps=n/pp,ttft=pp+load,switch=switch,cold_tok_s=cold['iid'],hit=d['h'],steady_tok_s=d['iid'],task_s=sec)

if __name__=='__main__':
    rows=[]
    for n,t,(pr,bw),f,(wide,k) in itertools.product((65536,131072),'um',[('low',2.15),('mid',2.85),('high',3.1)],(2,3,6,12,24,48),[(False,0),(True,0),(True,8)]):
        r=score(n,t,pr,wide,k,f,bw);rows.append(r)
        if pr=='mid' and f==3 and k:print(r)
    save('combined',rows);print('combined',len(rows))
