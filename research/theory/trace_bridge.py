"""Compare on the exact wave-07 synthetic traces. Same budget, mismatched-route fallbacks, whole-token waits."""
import runpy,math,json,statistics,hashlib,struct
from collections import deque
from decode import *
Q=D.parent/'agents/wave-07/legacy-cache';src=runpy.run_path(str(Q/'sim.py'));W=src['W']
assert src['L']==40 and src['K']==6 and src['E']==384
# Uniform fresh subset null, exponential tilt alternative. Under H0 E[exp(X)/Z]=1, no replacement.
logz=math.log(sum(comb(6,j)*comb(378,6-j)*math.exp(j) for j in range(7))/comb(384,6))
class Guard(src['Wave']):
    def __init__(self,cap,init,alpha):
        super().__init__('witness',cap,init);self.evidence=deque(maxlen=16);self.alpha=alpha
    def step(self,t,token):
        if t:
            overlap=sum(len(set(x)&set(y)) for x,y in zip(token,self.refs))
            self.evidence.append(overlap-40*logz)
        result=super().step(t,token)
        if len(self.evidence)!=16 or sum(self.evidence)<math.log(320/self.alpha):self.rec=False
        return result

def run():
    baseline={(r['seed'],r['scenario'],r['policy']):r for r in json.loads((Q/'results.json').read_text(encoding='utf8'))['records'] if r['mode']=='static' and r['gib']==8}
    cap=8*Gi-src['SCRATCH'];N=131072;bw=2.85;eff=.79
    a,non,_=base('u',N,bw,eff);costs=cost('u',N,bw,eff,50,'last',True);full=cost('u',N,bw,eff,0,'whole',True)
    assert tuple(x[0] for x in a.rows)==tuple(src['S'])
    records=[]
    for seed in W['SEEDS']:
        profiles,places=src['profile_layout'](cap,seed);init=tuple(src['prefix'](places,cap))
        for scenario in W['SCENARIOS']:
            route=tuple(W['trace'](scenario,seed,320,208));sha=hashlib.sha256(b''.join(struct.pack('<6H',*row)for token in route for row in token)).hexdigest()
            for rule in ('fetch2','fetch2_hi','lru','switch_b','witness','guard'):
                if rule=='guard':p=Guard(cap,init,.001)
                elif rule.startswith('fetch'):p=src['Legacy'](rule,profiles,places,cap,seed)
                else:p=src['Wave'](rule,cap,init)
                series=[];whole=[];D0=X=rec=0
                for t,row in enumerate(route):
                    miss,extra,peak,f,fe,sw,r=p.step(t,row);assert peak<=cap
                    if t<96:continue
                    D0+=sum(s*m for s,m in zip(src['S'],miss));X+=extra;rec+=r
                    series.append(non+sum(c[m] for c,m in zip(costs,miss)))
                    whole.append(non+sum(c[m] for c,m in zip(full,miss)))
                if rule!='guard':
                    ref=baseline[seed,scenario,rule];assert ref['trace_sha256']==sha and ref['demand_B']==D0 and ref['extra_B']==X
                secs=sum(series);slow=secs+X*1.002/(GB*bw);size=224*src['COLD']
                records.append(dict(scenario=scenario,seed=seed,rule=rule,hit=1-D0/size,extra_GiB=X/Gi,rec=rec,time=secs,time_charged=slow,whole_s=sum(whole),p95_s=sorted(series)[ceil(.95*len(series))-1],hash=sha))
    save('trace_bridge',records);rs=[]
    for key in sorted({(r['scenario'],r['rule'])for r in records}):
        z=[r for r in records if (r['scenario'],r['rule'])==key];assert len(z)==3
        mean=lambda k:sum(r[k] for r in z)/3
        rs.append(dict(scenario=key[0],rule=key[1],byte_hit_percent=100*mean('hit'),rec_windows=mean('rec'),tps_noextra=224/mean('time'),tps_charged=224/mean('time_charged'),extra_GiB=mean('extra_GiB'),last_ms_saved=(mean('whole_s')-mean('time'))*1000/224))
    save('trace_means',rs);print('cases',len(records),'aggregates',len(rs),'logZ',logz,'threshold',ceil(640*logz+math.log(320000)))
    for r in rs:print(r['scenario'],r['rule'],*(round(v,4) for v in list(r.values())[2:]))
if __name__=='__main__':run()
