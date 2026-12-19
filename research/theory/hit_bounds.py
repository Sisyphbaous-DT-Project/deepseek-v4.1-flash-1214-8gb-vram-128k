"""One known resource moment. Extreme sums of per-layer convex/concave envelopes."""
from decode import *

def bound(costs,sizes,h,upper):
    direction=-1 if upper else 1
    segments=[];tot=0
    for c,s in zip(costs,sizes):
        tot+=c[0];hull=[]
        for j,v in enumerate(c):
            x=j*s;y=direction*v
            while len(hull)>1:
                a,b=hull[-2];p,q=hull[-1]
                if (q-b)*(x-p)<(y-q)*(p-a):break
                hull.pop()
            hull.append((x,y))
        for (x,y),(p,q) in zip(hull,hull[1:]):segments.append(((q-y)/(p-x),p-x))
    demand=6*sum(sizes)*(1-h)
    for slope,span in sorted(segments):
        amount=min(span,demand);demand-=amount;tot+=amount*slope*direction
    assert abs(demand)<1e-4
    return tot

def report(tag,N,bw,h):
    a,non,prior=base(tag,N,bw,.79);co=cost(tag,N,bw,.79,50,'last',True)
    r=decode(tag,N,bw,h,.79,50,'last');r={k:r[k] for k in ('tag','N','bw','h','slow','iid','fast')}
    for key,sizes in [('count',[1]*40),('byte',[s for s,*_ in a.rows])]:
        r[key+'_slow']=1/(non+bound(co,sizes,h,True));r[key+'_fast']=1/(non+bound(co,sizes,h,False))
        assert r[key+'_slow']<=r['slow']+1e-8 and r['fast']<=r[key+'_fast']+1e-8
    return r
if __name__=='__main__':
    import random
    rng=random.Random(45)
    for j in range(60):
        c=[[rng.randrange(20) for _ in range(7)]for i in range(3)];sz=[rng.randrange(1,7) for i in range(3)]
        h=rng.random();u=6*sum(sz)*(1-h);pts=[]
        for i in range(3):
            l,m=[x for x in range(3) if x!=i]
            for k,v in itertools.product(range(7),repeat=2):
                t=(u-k*sz[l]-v*sz[m])/sz[i]
                if 0<=t<=6:
                    for b,d in itertools.combinations(range(7),2):
                        if b<=t<=d:pts.append(c[l][k]+c[m][v]+c[i][b]+(c[i][d]-c[i][b])*(t-b)/(d-b))
        assert abs(max(pts)-bound(c,sz,h,1))<1e-6 and abs(min(pts)-bound(c,sz,h,0))<1e-6
    rows=[report(t,n,b,h)for t,n,b,h in itertools.product('um',(65536,131072,262144),(2.15,2.85,3.1),(0,.25,.4,.55,.7,.8,.9,1))];save('bounds',rows)
    for r in rows:
        if r['N']==131072 and r['tag']=='u' and r['bw']==2.85:print([round(x,4) for x in list(r.values())[3:]])
