"""Historical stage-reuse evidence and fixed-fence residency optimization. Only synthetic counts and archived JSONL."""
import schedule as sc
from schedule import *
import json

# Within a barrier interval and a warm layer bank, the first miss pays link setup. A cached packet is read on device only.
def delay(times,mask,up,V=2):
    p=g=0.;finish=[]
    for i,t in enumerate(times):
        if not (mask>>i)&1:
            p=max(p,finish[i-V] if i>=V else 0)+up
        g=max(p,g)+t;finish.append(g)
    return g

@cache
def policy(tag,i,b,prof,pack,order,V,K,rule):
    s=model(tag).rows[i][0];u=384//pack;a=counts(b,384,order,pack);rate,_,_,_,_,f,_=PROF[prof]
    width=pack*s;up=width/GB/12.4
    calls=[sum(a[j:j+pack]) for j in range(0,384,pack)]
    ts=[max(model(tag).ew*x/GB/(rate*min(1,.30+.70*min(1,(x/pack)/16))),(width+x*3*5120*4)/GB/155) for x in calls]
    clusters=[ts[j:j+f] for j in range(0,u,f)]
    if rule=='optimal':
        states={0:(0.,())}
        for group in clusters:
            opt={}
            for m in range(1<<len(group)):
                n=m.bit_count();v=(delay(group,m,up,V),m)
                if n not in opt or opt[n]>v:opt[n]=v
            nxt={}
            for n,(c,path) in states.items():
                for x,(delta,m) in opt.items():
                    if n+x<=K:
                        value=(c+delta,path+(m,))
                        if n+x not in nxt or nxt[n+x]>value:nxt[n+x]=value
            states=nxt
        masks=states[K][1]
    else:
        idx=list(range(u))
        if rule=='suffix':idx.reverse()
        elif rule=='hot':idx.sort(key=lambda x:-calls[x])
        elif rule=='entry':idx.sort(key=lambda x:x%f)
        elif rule!='prefix':raise ValueError(rule)
        mask=sum(1<<i for i in idx[:K]);masks=[(mask>>(j*f))&((1<<len(z))-1) for j,z in enumerate(clusters)]
    wall=sum(delay(g,m,up,V) for g,m in zip(clusters,masks));end0=sum(delay(g,0,up,V) for g in clusters)
    assert sum(m.bit_count() for m in masks)==K and wall<=end0+1e-7
    return wall,end0,sum(window(delay(g,m,up,V),prof) for g,m in zip(clusters,masks)),sum(ts),(u-K)*up,(u-K)*width

original=sc.packets

def trial(N,B,G,K,rule,tag='u',profile='mid',pack=8,order='balance',duplicate=False,fee=0.):
    assert G>B and K*pack<=384
    ref=case(N,tag,B,G,512,profile,pack,order,duplicate=duplicate)
    def staged(t,i,b,hot,prof,p,o,H,V):
        old=original(t,i,b,hot,prof,p,o,H,V)
        if not hot:return old
        v,v0,sp,g,x,w=policy(t,i,b,prof,p,o,V,K,rule)
        same(v0,old[0]);same(g,old[3]);return v,0.,x,g,sp,0.,w
    try:
        sc.packets=staged
        now=case(N,tag,B,G,512,profile,pack,order,duplicate=duplicate)
    finally:sc.packets=original
    # Assign directly to dedicated reusable slots on first upload. Charge optional extra setup per hot reuse.
    count=N//G*(G//B-1)*20*K
    diff=ref['raw_s']-now['raw_s'];extra=K*pack*max(x[0] for x in model(tag).rows[:20])/Gi
    assert abs(ref['expert_GB']-now['expert_GB'])<1e-8
    v=ref['ppVRAM']+extra
    return dict(tag=tag,N=N,B=B,G=G,K=K,policy=rule,profile=profile,order=order,dup=duplicate,fit=ref['fit'] and v<=4.95,vram=v,ram=ref['ppRAM'],saved_h2d=ref['weightH2D_GB']-now['weightH2D_GB'],ssd=ref['expert_GB'],seconds0=ref['raw_s'],seconds=now['raw_s']+count*fee*1e-6,saved_s=diff-count*fee*1e-6,fee_limit_us=diff*1e6/count if count else 0)

def same(x,y):assert abs(x-y)<1e-7,(x,y)

def old_log():
    raw=[json.loads(line) for line in (D.parent/'references/qwen4/results/cross-chunk-kv-residency/artifact/ablation.jsonl').read_text(encoding='utf8').splitlines()]
    pairs=[]
    for n,p in itertools.product(('65536','262144','524288'),'AB'):
        a,b=sorted((r for r in raw if r['case']==n and r['pair']==p),key=lambda r:r['reuse']);x,y=a['prefix'][0],b['prefix'][0]
        assert a['prompt_sha256']==b['prompt_sha256'] and a['new_tokens']==b['new_tokens'] and x['stages']==y['stages']+y['reuses']
        f=a['prefill_ms']/1000;t=b['prefill_ms']/1000;gain=(x['payload_bytes']-y['payload_bytes'])/GB/13.3
        pairs.append(dict(N=n,pair=p,tok=a['new_tokens'],calls=x['stages'],after=y['stages'],payload0=x['payload_bytes'],payload1=y['payload_bytes'],pp0=f,pp1=t,hash=a['output_sha256']==b['output_sha256'],nominal_copy_s=gain,gain_tps_pct=100*(f/t-1),residual_s=f-t-gain,pcie0=a['pcie_gbs'],pcie1=b['pcie_gbs']))
    save('historical',pairs);return pairs

if __name__=='__main__':
    print('pairs',old_log()[-2:]);rows=[]
    for tag,n,dup,order in itertools.product('um',(65536,131072),(False,True),('balance','hotfirst')):
        for k in (0,1,4,8,10,12,16,20):
            group=[trial(n,4096,16384,k,r,tag=tag,order=order,duplicate=dup) for r in ('prefix','suffix','hot','entry','optimal')]
            rows.extend(group)
            if tag=='u' and n==131072 and not dup and order=='balance':print(k,round(group[0]['vram'],3),[(r['policy'],round(r['saved_s'],4)) for r in group])
    for prof in ('low','high','io','unideal'):
        for k in (4,8,12,16):
            for rule in ('suffix','hot','entry','optimal'):rows.append(trial(131072,4096,16384,k,rule,profile=prof))
    save('reuse',rows);print('trials',len(rows),sum(z['fit'] for z in rows))
