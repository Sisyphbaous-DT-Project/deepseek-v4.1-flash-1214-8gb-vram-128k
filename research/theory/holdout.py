"""Paired exchangeability experiment. Tests a trigger, not cache performance or model output."""
from trace_bridge import *
import random
from itertools import product

def generate(name,seed):
    if name in ('iid','stable','markov','shift','flicker'):
        yield from W['trace'](name,seed,320,208);return
    rng=random.Random(seed);row=()
    for step in range(320):
        retain={'linked_return':.60,'weak_return':.05,'late_return':.60 if step>=208 else 0}.get(name,0)
        keep=[e for e in row if rng.random()<retain] if retain else []
        pool=[e for e in range(384) if e not in keep];row=tuple(keep+rng.sample(pool,6-len(keep)))
        yield (row,)*40

def overlap(a,b):return sum(len(x&y) for x,y in zip(a,b))
def compare(name,seed):
    last=None;recent=deque(maxlen=16);tests=deque(maxlen=32);a=b=False;na=nb=0;block=[];first=None;second=None
    for t,rows in enumerate(generate(name,seed)):
        current=list(map(set,rows))
        if t>=96:na+=a;nb+=b
        if last is not None:
            recent.append(overlap(last,current));a=(len(recent)==16 and sum(recent)>=114)
            if a and first is None:first=t+1
        last=current;block.append(current)
        if len(block)==4:
            A,B,C,D0=block;z=overlap(A,B)+overlap(C,D0)-overlap(A,C)-overlap(B,D0)
            tests.append(math.log(1.9 if z>0 else .1 if z<0 else 1));block=[]
            b=sum(tests)>=math.log(80/.001)
            if b and second is None:second=t+1
    return dict(scenario=name,seed=seed,old_evidence_windows=na,paired_evidence_windows=nb,old_first=first,paired_first=second)
if __name__=='__main__':
    rows=[]
    for task in ('iid','stable','markov','shift','flicker','linked_iid','linked_return','weak_return','late_return'):
        tmp=[compare(task,seed) for seed in range(17001,17017)];rows+=tmp
        print(task,*[(k,sum(r[k] is not None for r in tmp))for k in ('old_first','paired_first')],*[sum(r[k]for r in tmp)/len(tmp) for k in ('old_evidence_windows','paired_evidence_windows')])
    save('holdout',rows)
    # Finite exhaustive distribution check for zero, positive, negative and highly imbalanced overlap.
    for p in (.05,.25,.5,.95):
        E=0
        for a,b,c,d in product(range(2),repeat=4):
            z=(a==b)+(c==d)-(a==c)-(b==d);k=a+b+c+d
            E+=p**k*(1-p)**(4-k)*(1.9 if z>0 else .1 if z<0 else 1.)
        assert abs(E-1)<1e-10
