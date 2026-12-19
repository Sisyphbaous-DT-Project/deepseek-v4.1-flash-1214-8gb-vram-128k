"""Two-state average-reward scheduling, with observable signals and correlated costs. Exact for the finite assumed law."""
from rolling import *
# Probability per renewal, lane copy, lookup availability, lookup conditional passes, MRE passes.
DOM=[(.40,.08,.02,(.40,.3,.2,.15,.1),(.76,.68,.62,.54,.48)),(.25,.35,.42,(.88,.86,.83,.79,.73),(.91,.87,.84,.80,.75)),(.20,.70,.95,(.99,.985,.98,.97,.96),(.96,.94,.91,.9,.88)),(.15,.70,.08,(.65,.40,.28,.24,.20),(.99,.985,.98,.975,.97))]
AR=('AR',(1,));ACT=[AR]+[(k,x)for k in ('lookup','MRE')for b in range(2,7)for x in parts(b)]
@cache
def payoff(resident,host,pin,prev,action,domain,profile,bw):
    k,seq=action;_,r,c,al,am=DOM[domain];n=131072;tag='u';slots=0
    m=target(n,tag);mem=placement(n,tag,resident,host,slots);assert mem['fit']
    f=(mem['cache']-(m.ex/64/Gi if pin else 0))*Gi*.93/m.ex;assert f>0
    h=.8*old.mass(old.routing(384,6,.6),f)/6+.2*f
    avail=c if k=='lookup' else 1.;probs=al if k=='lookup' else am
    # Legal signal observed before proposal. All modes using a loaded drafter keep taps current even on bypass.
    t0,io=draft(k,0,mem['host_slots'] if k=='MRE' else 0,bw,'skew',1.)
    if k!='MRE' and resident=='MRE':t0+=.003
    sv=[1.]
    for p in probs:sv.append(sv[-1]*p)
    at=0;v=0;t=t0;probok=1-avail
    for j,b in enumerate(seq):
        z=segment_pair(n,tag,b,bw,profile,h,r)[int(pin and (prev or j>0))]
        # On reach the cost is domain-conditional, only then mixed over posterior.
        t+=avail*sv[at]*(z[0]+mem['upload_s']+(.003 if j else 0));io+=avail*sv[at]*z[1];v+=sv[at]*b
        at+=b;probok+=avail*(sv[at-1]-sv[at] if j<len(seq)-1 else sv[at-1])
    single=segment_pair(n,tag,1,bw,profile,h,r)[int(pin and prev)]
    t+=(1-avail)*(single[0]+mem['upload_s']);io+=(1-avail)*single[1]
    y=sum(sv[:at]);t+=avail*(.006*(1-sv[at-1])+.003*(v-y))
    assert 0<=probok<=1+1e-7 and io/bw<=t+1e-7
    return 1+avail*(y-1),t,probok if pin else 1.,io

@cache
def matrix(resident,host,pin,profile,bw,signal):
    # Symmetric noisy label, c=1/4 uninformative. Done before any candidate is drawn.
    mat={};allowed=[a for a in ACT if resident=='MRE' or a[0]!='MRE']
    for prev,s in itertools.product((0,1),range(4)):
        weights=[p[0]*(signal if i==s else (1-signal)/3)for i,p in enumerate(DOM)]
        for act in allowed:
            values=[payoff(resident,host,pin,prev,act,i,profile,bw) for i in range(4)]
            mat[prev,s,act]=tuple(sum(w*x[d] for x,w in zip(values,weights)) for d in range(4))
    return mat

def opt(resident,host,pin,signal,policy,profile='cpu',bw=2.85):
    mat=matrix(resident,host,pin,profile,bw,signal)
    acts=[a for a in ACT if a[0] in policy];pol=[[AR]*4 for _ in range(2)]
    def evaluate():
        stat=[]
        for prev in (0,1):
            rows=[mat[prev,s,pol[prev][s]] for s in range(4)]
            stat.append(tuple(sum(z) for z in zip(*rows)))
        a,b=stat;valid=a[2]/(a[2]+1-b[2]);y,t,_,io=[(1-valid)*x+valid*z for x,z in zip(a,b)]
        rate=y/t;bias=(b[0]-a[0]-rate*(b[1]-a[1]))/(1+a[2]-b[2]);return rate,bias,valid,io/y
    for it in range(64):
        rate,bias,valid,gb=evaluate();changed=False
        for prev,s in itertools.product((0,1),range(4)):
            def f(action):
                y,t,p,_=mat[prev,s,action];return y-rate*t+bias*p
            alt=max(acts,key=f)
            if pol[prev][s] not in acts or f(alt)>f(pol[prev][s])+1e-12:pol[prev][s]=alt;changed=True
        if not changed:break
    assert not changed
    for prev in (0,1):
        sm=0
        for s in range(4):
            y,t,p,_=mat[prev,s,pol[prev][s]];sm+=y-rate*t+bias*p
        assert abs(sm-prev*bias)<1e-8
    label=lambda p:' '.join(k[0]+''.join(map(str,x))for k,x in p)
    return dict(resident=resident,host=host,pin=pin,signal=signal,policy='/'.join(policy),profile=profile,bw=bw,rate=rate,valid=valid,gb=gb,invalid_action=label(pol[0]),valid_action=label(pol[1]))
if __name__=='__main__':
    rows=[]
    for (profile,bw),signal,pin in itertools.product([('cpu',2.85),('cpu',2.15),('fastcpu',2.85)],(.25,.65,.85,1.),(True,False)):
        for k,hosts,families in [('AR',[0],[('AR',)]),('lookup',[0],[('AR','lookup')]),('MRE',[0,.25,.5,1],[('MRE',),('AR','MRE'),('AR','lookup','MRE')])]:
            for host,policy in itertools.product(hosts,families):rows.append(opt(k,host,pin,signal,policy,profile,bw))
    save('adaptive',rows);print(len(rows))
    for signal in (.25,.65,.85,1.):
        for p in ('AR','AR/lookup','MRE','AR/MRE','AR/lookup/MRE'):
            x=max((r for r in rows if r['profile']=='cpu' and r['bw']==2.85 and r['signal']==signal and r['policy']==p),key=lambda r:r['rate'])
            print(signal,p,x['host'],x['pin'],round(x['rate'],4),round(x['gb'],3),x['valid_action'])
