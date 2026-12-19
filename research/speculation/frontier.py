"""Minimum-cost verification for any linear candidate source, with or without one-row reservation. No architecture-specific speed assumed."""
from rolling import *

def inverse(k,a,r,pin,profile='cpu',n=131072,bw=2.85,tag='u'):
    # Same 96-slot footprint and dense displacement. Solve every split of up to k+1 rows with the same survival, regardless of proposer.
    mem=placement(n,tag,'MRE',.25);cache=mem['cache']-target(n,tag).ex/64/Gi*pin
    f=cache*.93*Gi/target(n,tag).ex;h=.8*old.mass(old.routing(384,6,.6),f)/6+.2*f
    c=[None]+[segment_pair(n,tag,b,bw,profile,h,r) for b in range(1,k+2)];S=[a**i for i in range(k+1)];Y=sum(S)
    best=math.inf;opt=None
    for seq in parts(k+1):
        ends=list(itertools.accumulate(seq));p=(S[-1]+sum(S[j-1]-S[j] for j in ends[:-1]))*pin
        t=0.;calls=0.;j=0
        for b in seq:
            (ct,cd,_),(wt,wd,_)=c[b];pr=p if j==0 else int(pin)
            calls+=b*S[j];t+=S[j]*((1-pr)*ct+pr*wt+mem['upload_s']+.003*(j>0));j+=b
        t+=.006*(1-S[-1])+.003*(calls-Y)
        if t<best:best=t;opt='+'.join(map(str,seq))
    ar=best_ar(n,tag,r,bw,profile)
    return dict(k=k,a=a,r=r,profile=profile,pin=pin,plan=opt,Y=Y,verify_s=best,zero=Y/best,ar=ar,Ttie_ms=1000*(Y/ar-best),T3_ms=1000*(Y/3-best),T5_ms=1000*(Y/5-best))

@cache
def best_ar(n,tag,r,bw,profile):return best('AR',n=n,tag=tag,r=r,bw=bw,profile=profile,a=0)['tps']

def analysis():
    results=[]
    for a,r,k,profile in itertools.product((.80,.9,.95,.99),(.3,.7,.85,.95),(1,2,3,4,5,6,8,12),('cpu','fastcpu')):
        z=min((inverse(k,a,r,p,profile) for p in (False,True)),key=lambda x:x['verify_s']);results.append(z)
        if k<=5:
            y=[x for p in (False,True)for x in measures(131072,'u','MRE',.25,0,r,a,profile=profile,pin=p)if sum(map(int,x['plan'].split('+')))==k+1]
            assert abs(min(x['sec']-x['Tdraft'] for x in y)-z['verify_s'])<1e-7
    save('frontier',results)
    for r in results:
        if r['a']==.95 and r['r'] in (.3,.7,.95) and r['profile']=='cpu' and r['k'] in (1,3,5,8,12):print(r['r'],r['k'],r['plan'],*[round(r[x],2)for x in ('zero','Ttie_ms','T3_ms','T5_ms')])
    print('points',len(results),'over5',sum(x['T5_ms']>0 for x in results))
if __name__=='__main__':analysis()
