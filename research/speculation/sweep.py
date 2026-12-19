"""Fixed-placement grids, break-even and a stronger AR control. Run offline from this directory."""
from model import *

def pinned(n,tag,r,bw,profile):
    m=target(n,tag);p=placement(n,tag,'AR',0);remaining=p['cache']-m.ex/64/Gi
    assert remaining>=0
    f=remaining*Gi*.93/m.ex
    mass=.8*old.mass(old.routing(384,6,.6),f)/6+.2*f
    h=1-(1-mass)*(1-r)
    return winner(n=n,tag=tag,kind='AR',bw=bw,profile=profile,h=h)['tps'],h

def choices(kind):
    if kind in ('AR','lookup'):return [(0,0)]
    return list(itertools.product((0,.25,.5,1),(0,24,48,108)))

def criterion(goal,params):
    def can(r):return winner(r=r,**params)['tps']>=goal
    if can(0):return 0.
    if not can(1):return None
    l,u=0,1
    for j in range(21):
        m=(l+u)/2
        if can(m):u=m
        else:l=m
    return u

def table():
    rows=[];winners=[];catalog=[];traces=[];threshold=[];pressure=[]
    for n,tag in itertools.product((65536,131072),('u','m','stc_proxy')):
        for kind in DRAFT:
            for host,slots in choices(kind):
                for extra in ([96,192,384] if kind not in ('AR','lookup')else[192]):
                    p=placement(n,tag,kind,host,slots,extra)
                    catalog.append(dict(n=n,tag=tag,kind=kind,host=host,extra=extra,**p))
        for r in (0,.08,.30,.50,.70,.85,.95):
            ar=winner(n=n,tag=tag,kind='AR',r=r)['tps'];recent,rhit=pinned(n,tag,r,2.85,'cpu')
            for a in (.6,.8,.9,.95,1.):
                for kind in ('lookup','MRE','XS2','stock','hyp1'):
                    group=[]
                    for host,slots in choices(kind):
                        q=cycle(n=n,tag=tag,kind=kind,host=host,slots=slots,a=a,r=r)
                        if not q:continue
                        best=max(q,key=lambda s:s['tps']);one=max((x for x in q if '+' not in x['plan']),key=lambda s:s['tps'])
                        group.append(best|dict(single=one['tps'],single_k=one['k'],ar=ar,pin_ar=recent,pin_hit=rhit,relative=best['tps']/max(ar,recent)))
                    if group:winners.append(max(group,key=lambda z:z['tps']));rows.extend(group)
    # Limit pressure and kernel changes to the nominal MRE, separately compare every ordinary baseline.
    for profile,bw,a,r,extra,slow,hot in itertools.product(('cpu','fastcpu','gpu'),(2.15,2.85,3.1),(.8,.95),(.30,.70,.90),(96,192,384),(1.,2.),('skew','uniform')):
        ar=winner(kind='AR',profile=profile,bw=bw)['tps'];pin,hp=pinned(131072,'u',r,bw,profile)
        opts=[]
        for host,slots in choices('MRE'):
            q=cycle(profile=profile,host=host,slots=slots,bw=bw,a=a,r=r,extra=extra,slow=slow,hot=hot)
            if q:opts.append(max(q,key=lambda x:x['tps']))
        b=max(opts,key=lambda x:x['tps']);pressure.append(b|dict(ar=ar,pin=pin,pin_hit=hp,relative=b['tps']/max(pin,ar)))
    for profile,kind,a,h in itertools.product(('cpu','fastcpu','gpu'),('MRE','lookup'),(.8,.9,.95,1.),(.20,.25,.4,.6,.8)):
        kw=dict(profile=profile,kind=kind,a=a,h=h,host=int(kind=='MRE'),slots=0)
        best=winner(**kw,r=1)
        threshold.append(dict(profile=profile,kind=kind,a=a,h=h,perfect_r=best['tps'],r2=criterion(2,kw),r3=criterion(3,kw),r4=criterion(4,kw),r5=criterion(5,kw)))
    for a,r in itertools.product((.8,.95),(.08,.3,.7,.9)):
        for host,slots in choices('MRE'):
            traces.extend(cycle(a=a,r=r,host=host,slots=slots))
    for name,tab in [('inventory',catalog),('plans',traces),('placements',rows),('best',winners),('limits',threshold),('pressure',pressure)]:
        save(name,tab);print(name,len(tab))
    for x in winners:
        if x['N']==131072 and x['tag']=='u' and float(x['a']) in (.8,.95) and x['kind']=='MRE':print(x['a'],x['r'],x['plan'],x['slots'],x['host'],*[round(x[k],3) for k in ('cache','h','draft_s','single','tps','ar','pin_ar','relative')])
if __name__=='__main__':table()
