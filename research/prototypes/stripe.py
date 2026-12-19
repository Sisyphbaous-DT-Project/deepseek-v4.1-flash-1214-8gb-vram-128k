"""Reference execution order for streamed MoE prefill. Synthetic causal network, no model weights."""
from pathlib import Path
import random,math,json,hashlib,struct,collections
D=Path(__file__).resolve().parent
# The gather/scatter schedule is independent of the synthetic FFN below.
def schedule(routes,sizes):
 buckets=collections.defaultdict(list)
 for t,ids in enumerate(routes):
  assert len(ids)==len(set(ids))
  for rank,e in enumerate(ids):buckets[e].append((t,rank))
 # Frontload experts that release early reduction ranks per transferred byte.
 order=sorted(buckets,key=lambda e:(-sum(1/(r+1)**2 for t,r in buckets[e])/sizes[e],e))
 return buckets,order

def finish(routes,X,weights,shared,ffn,sizes,mode):
 y=shared.copy();n=len(X);k=len(routes[0]);pending=[{} for i in X];next_rank=[0]*n;peak=stored=0
 buckets,order=schedule(routes,sizes)
 if mode=='reference':
  for t in range(n):
   for j,e in enumerate(routes[t]):y[t]+=weights[t][j]*ffn(e,X[t])
  return y,0,len(order)
 if mode=='id':order.sort()
 if mode=='reverse':order.reverse()
 for e in order: # one cold expert fetch, then all its assignments
  for t,j in buckets[e]:
   v=weights[t][j]*ffn(e,X[t]);assert j>=next_rank[t]
   if j!=next_rank[t]:pending[t][j]=v;stored+=1;peak=max(peak,stored);continue
   y[t]+=v;next_rank[t]+=1
   while next_rank[t] in pending[t]:
    y[t]+=pending[t].pop(next_rank[t]);next_rank[t]+=1;stored-=1
 assert not stored and next_rank==[k]*n
 return y,peak,len(order)

def run(seed,n,block,tile,policy):
 rng=random.Random(seed);L=7;E=43;k=6
 # State per position is a four-stream residual and a mix inherited from the prior block.
 a=[([rng.uniform(-1,1) for _ in range(4)],[1.,0.,0.,0.]) for i in range(n)]
 kv=[[] for l in range(L)];events={};peak=loads=0;ids=[]
 for start in range(0,n,block):
  stop=min(n,start+block)
  for l in range(L):
   X=[];R=[];W=[];S=[];carry=[]
   for sub in range(start,stop,tile):
    for i in range(sub,min(sub+tile,stop)):
     streams,pre=a[i];u=sum(x*w for x,w in zip(streams,pre))
     if l in (1,4):u+=((i*19+seed)%23)*.001
     assert len(kv[l])==i;kv[l].append(math.tanh(u));source=l//3*3
     # Even when a source was built ahead, never expose a future position.
     v=sum(kv[l][max(0,i-7):i+1])*.03+sum(kv[source][max(0,i-16):i+1:2])*.01
     mid=[math.tanh(x+v) for x in streams];x=sum(mid)/4
     z=[math.sin((l+1)*(e+1)*.27+x*(e+1)+v) for e in range(E)]
     ranks=sorted(range(E),key=lambda e:(-z[e],e))[:k];wt=[math.exp(z[e]) for e in ranks];sw=sum(wt)
     X.append(x);R.append(ranks);W.append([w/sw for w in wt]);S.append(x*.2);carry.append((mid,[.25+math.sin(x*j)*.01 for j in range(4)]));events[l,i]=tuple(ranks)
   Y,p,f=finish(R,X,W,S,lambda e,x:math.sin(x*(e+1)*.12-l*.13),[1+(e%3)*.05 for e in range(E)],policy)
   peak=max(p,peak);loads+=f
   for t,y in enumerate(Y):
    mid,pre=carry[t];a[start+t]=([math.tanh(x+y*(j+1)*.12) for j,x in enumerate(mid)],pre)
 return dict(digest=hashlib.sha256(repr((a,sorted(events.items()),kv)).encode()).hexdigest(),peak=peak,fetches=loads)

def experiment():
 results=[]
 for seed,n in [(0,1),(23,17),(1214,259),(7,513)]:
  ref=run(seed,n,16,16,'reference')
  for stripe in [16,63,128,512]:
   for policy in ['id','weighted','reverse']:
    out=run(seed,n,stripe,16,policy);assert out['digest']==ref['digest'];results.append(dict(seed=seed,n=n,stripe=stripe,policy=policy,reference_fetches=ref['fetches'],**out))
 # Real geometry for schedule and memory only. Generate one layer of distinct top-k uniform IDs.
 sweep=[]
 for n in [512,2048,4096,8192,16384]:
  rng=random.Random(n);R=[rng.sample(range(384),6) for i in range(n)];X=[1.]*n;W=[[1.]*6]*n
  for mode in ['id','weighted','reverse']:
   Y,peak,loads=finish(R,X,W,[0.]*n,lambda e,x:x,[1]*384,mode);assert Y==[6.]*n
   sweep.append(dict(n=n,mode=mode,max_slots=peak,peak_MiB=peak*5120*4/2**20,worst_MiB=5*n*5120*4/2**20,loads=loads,baseline=sum(len(set(e for r in R[s:s+512] for e in r)) for s in range(0,n,512))))
 (D/'stripe.json').write_text(json.dumps(dict(parity=results,shapes=sweep),indent=1));print('parity',len(results),'examples',results[-2],sweep[-5:])
if __name__=='__main__':experiment()
