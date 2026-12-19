"""Renewal model with one protected previous target row, invalidated on rollback. Dynamic path selection."""
from sweep import *

@cache
def segment_pair(n,tag,b,bw,profile,h,r):
    cold=segment(n,tag,b,bw,profile,h,r)
    # When there is a protected prior row only new cold lane draws require I/O.
    warm=segment(n,tag,b,bw,profile,1-(1-h)*(1-r),0.)
    return cold,warm

def measures(n,tag,kind,host,slots,r,a,bw=2.85,profile='cpu',coverage=1.,pin=True,extra=192,stay=.0):
    # stay is an additive per-evaluated-row staging/copy time. Independent coverage and survival per round, constant profile.
    m=target(n,tag);lay=placement(n,tag,kind,host,slots,extra)
    if not lay['fit']:return []
    static=lay['cache']-(m.ex/64/Gi if pin else 0)
    if static<0:return []
    f=static*Gi*.93/m.ex;h=.8*old.mass(old.routing(384,6,.6),f)/6+.2*f
    T,D0=draft(kind,slots,lay['host_slots'],bw,'skew',1.)
    # No proposal still pays full current draft/search. Valid pin only if last evaluated row becomes the last committed input.
    probs=(a,)*5 if isinstance(a,(float,int)) else tuple(a);surv=[1.]
    for p in probs:surv.append(surv[-1]*p)
    v=[None]+[segment_pair(n,tag,b,bw,profile,h,r) for b in range(1,7)]
    out=[]
    for N in ([1] if kind=='AR' else range(2,7)):
        Y=sum(surv[:N]);totalY=1+coverage*(Y-1)
        for seq in parts(N):
            ends=list(itertools.accumulate(seq));ok=surv[N-1]+sum(surv[e-1]-surv[e] for e in ends[:-1])
            p0=(1-coverage+coverage*ok)*int(pin);at=0;calls=0.;wall=T;io=D0
            for b in seq:
                prob=surv[at];warm=(p0 if at==0 else int(pin));cold,live=v[b]
                wall+=coverage*prob*(cold[0]*(1-warm)+live[0]*warm+lay['upload_s']+(.003 if at else 0)+stay*b)
                io+=coverage*prob*(cold[1]*(1-warm)+live[1]*warm);calls+=prob*b;at+=b
            co,li=v[1];wall+=(1-coverage)*(co[0]*(1-p0)+li[0]*p0+lay['upload_s']+stay)
            io+=(1-coverage)*(co[1]*(1-p0)+li[1]*p0)
            wall+=coverage*(.006*(1-surv[N-1])+.003*max(0.,calls-Y))
            assert wall>=io/bw-1e-7 and 0<=p0<=1+1e-7
            out.append(dict(n=n,tag=tag,kind=kind,host=host,slots=slots,r=r,a=str(a),bw=bw,profile=profile,coverage=coverage,pin=pin,stay=stay,static=static,h_static=h,pvalid=p0,Y=totalY,plan='+'.join(map(str,seq)),Tdraft=T,GB=io/totalY,sec=wall,tps=totalY/wall))
    return out

def best(kind,options=None,**params):
    rows=[z for host,slots in (options or choices(kind)) for pin in (False,True) for z in measures(kind=kind,host=host,slots=slots,pin=pin,**params)]
    return max(rows,key=lambda z:z['tps'])

def run():
    tab=[];limit=[];dyn=[]
    for n,tag,profile,bw in [(131072,'u','cpu',2.85),(65536,'u','cpu',2.85),(131072,'m','cpu',2.85),(131072,'u','cpu',2.15),(131072,'u','fastcpu',2.85),(131072,'stc_proxy','cpu',2.85)]:
        for r in (0,.08,.30,.50,.70,.85,.95):
            q=dict(n=n,tag=tag,profile=profile,bw=bw,r=r);ar=best('AR',a=0.,**q)['tps']
            for a in (.60,.80,.90,.95,1.):
                for k,c in [('lookup',.25),('lookup',1.),('MRE',.75),('MRE',1.)]:
                    y=best(k,a=a,coverage=c,**q)
                    tab.append(y|dict(ar=ar,relative=y['tps']/ar))
    # Inverse budget using exact goal condition. For an arbitrary new drafter (incl DFlash), assume the same 192 MiB graph and placement as MRE-25, no claims about actual fit.
    for r,a in itertools.product((.08,.3,.5,.7,.85,.95),(.60,.80,.90,.95,1.)):
        q=dict(n=131072,tag='u',profile='cpu',r=r,a=a)
        ar=best('AR',**q)['tps']
        rr=[v for pin in (True,False) for v in measures(kind='MRE',host=.25,slots=0,pin=pin,**q)]
        for goal in (ar,3,4,5):
            for k in range(1,6):
                left=lambda x:x['Y']/goal-(x['sec']-x['Tdraft'])
                w=max([x for x in rr if sum(map(int,x['plan'].split('+')))==k+1],key=left)
                limit.append(dict(r=r,a=a,k=k,goal=goal,ar=ar,plan=w['plan'],pin=w['pin'],max_draft_ms=left(w)*1000))
    save('rolling',tab);save('draft_budget',limit)
    print(len(tab),len(limit))
    for z in tab:
        if z['tag']=='u' and z['profile']=='cpu' and z['n']==131072 and z['a'] in ('0.8','0.95') and z['kind']=='MRE' and z['coverage']==1 and z['bw']==2.85:print(z['r'],z['a'],z['host'],z['slots'],z['pin'],z['plan'],*[round(z[k],4)for k in ('pvalid','ar','tps','relative','GB')])
if __name__=='__main__':run()
