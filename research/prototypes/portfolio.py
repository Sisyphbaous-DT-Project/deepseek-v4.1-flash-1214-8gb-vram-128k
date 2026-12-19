"""Release model v2 for the joint search. Reuses audited per-half costs from joint.py; that file's fit/dec/total columns are superseded."""
from joint import *
import statistics
# No GPU runtime kernels are called. All figures are simulated. Results include N prompt + Y generated positions.
@cache
def phase(tag,n,cap,hot,keep):
 m=Model(layout=tag,context=cap,prompt=n,ngl=21,batch=128,ubatch=128,ram_cache=keep,zipf=hot,concat=0)
 step=m.step(n+512,trace=True);costs=[r['critical_s'] for r in step['layers']];return m,step,costs,step['critical_s']-sum(costs)
@cache
def package(l,r,row):
 a,b=model(l),model(r);data=a.rows[:20]+b.rows[20:];size=sum(s*384+d for s,d,_,_ in data)+a.emb+b.out+row*768022850+max(a.h['overhead'],b.h['overhead'])
 return data,size
@cache
def plan(tag,n,cap):return Model(layout=tag,context=cap,prompt=n).mem

def predict(n,l,r,row,enc,tail,mode,prof,ov=.65,gather=False,alias=True,plehit=.15,hot=.60,keep=8,unfused=False):
 assert n%enc==0 and mode in ('all','exact','short') and n+1024<=1048576
 cap=n+1024;data,storage=package(l,r,row);a,b=model(l),model(r);ex,dense,att,bw=profiles[prof]
 t=n if mode=='all' else (2560 if mode=='exact' else 140);omit=n-t;actual_tail=min(t,tail);g=max(enc,actual_tail)
 x=serve(l,n,enc,'all',0,ov,1.002,False,prof);y=serve(r,n,tail,mode,1,ov,1.002,gather,prof)
 # CED owner full writes. Missing-row projection charges 10M MAC/position and H2D matrix per producer pass.
 proj=(omit*1e7/dense/GB+math.ceil(omit/enc)*.02/12.4) if omit else 0
 writes=n*(40*512+2.5*640)*2-omit*20*512*2
 # Directory gather + block selection traffic. Conservative consumer index-key estimate.
 gather_B=4*t*min(16384,n)*256 if gather else 0
 penalty=(writes+gather_B)/GB/155
 # Candidate IDs and top-k are compact per position; optional duplicate residual is a stress test.
 pe=n*48*(4096+row-math.gcd(4096,row))*(1-plehit)/GB;pio=pe/.117
 retained=(t*(5120*4*4+16) if omit else 0);handoff=retained/GB*(1/11.5+1/12.4)
 act=g*((11+(0 if alias else 4))*5120*4+72+96+192+512*4+2048*4)
 w=plan(l,n,cap);kv=w['kv_MiB']*2**20;scratch=w['workspace_each_MiB']*2**20
 if unfused:scratch+=max(0,(8*32-4)*cap*64)
 staging=max(d for _,d,_,_ in data);dma=max(s for s,*_ in data)*16
 vm=.70+(kv+max(staging,b.out)+scratch+dma+act)/Gi
 hd=sum(d for _,d,_,_ in data)+a.emb+b.out;hm=2.3+(hd+dma+retained)/Gi
 # Only change between pp and decode after barrier, release activation and staging pools. Keep a host KV mirror allowance.
 left,sa,ca,ea=phase(l,n,cap,hot,keep);right,sb,cb,eb=phase(r,n,cap,hot,keep)
 # Extra 256 MiB spare host on switch. Source 20 aligns with GPU start.
 dm=left.mem['ram_GiB'];dv=right.mem['vram_GiB'];switch_host=hm+(kv+staging)/Gi+.25
 dtime=sum(ca[:20]+cb[20:])+eb
 # Decode style is untested dual-address. First generation wholly cold until cache warm-up. External hot set is NOT seeded for free.
 move=right.mem['dense_vram_GiB']*Gi/GB/12.4+kv/GB/11.5+1.0
 load=6+hd/GB/3.15
 sec=x[0]+y[0]+proj+penalty+pio+handoff+.010
 free=(298391957504-storage)/Gi;ok=free>=25 and max(dv,vm)<=4.95 and max(hm,dm,switch_host)<=15.00001 and left.mem['fit'] and right.mem['fit']
 # Conservative extra disk time for first min(32,Y-1) steps to fill hot slots; separate scenario, not a guaranteed upper bound.
 warmup=32*sum(s*6 for s,*_ in data)/GB*max(sa['hit'],sb['hit'])/bw
 total=sec+move+load+dtime*1023+warmup
 ans=dict(N=n,context=cap,first=l,last=r,row=row,B=enc,T=tail,tail_n=t,mode=mode,profile=prof,ov=ov,idx=gather,alias=alias,plehit=plehit,unfused=unfused,storage_GB=storage/GB,free_GiB=free,pp_RAM=hm,pp_VRAM=vm,d_RAM=dm,d_VRAM=dv,switch_RAM=switch_host,fit=ok,expert_GB=x[4]/GB+y[4]/GB,ple_GB=pe,io_s=x[1]+y[1]+pio,gpu_s=x[2]+y[2]+penalty+omit*1e7/dense/GB,transfer_s=x[3]+y[3]+handoff+math.ceil(omit/enc)*.02/12.4,switch_s=move,load_s=load,extra_warm_s=warmup,decode_cold_expert_GB=sum(s*6 for s,*_ in data)/GB,pp_s=sec if ok else None,pp_tps=n/sec if ok else None,decode_hot=1/dtime if ok else None,cold_ttft=sec+load if ok else None,total1024_s=total if ok else None)
 if ok:assert sec>=max(ans['io_s'],ans['gpu_s'],ans['transfer_s']) and cap>=n+1024
 return ans
weights=[('u','u',144),('m','m',144),('a','a',84),('q','q',176),('q','q',144),('q','q',84),('u','u',84),('u','m',144),('m','u',144),('u','q',144),('q','u',144)]
for tag,row in [('std',84),('gs',110)]:
 if (D.parent/'data'/(tag+'-layout.json')).exists():weights.append((tag,tag,row))
if __name__=='__main__':
 grid=[];best=[];ab=[]
 for n,(l,r,row),mode in itertools.product([65536,131072,262144],weights,['all','exact','short']):
  tmp=[]
  for enc,tail,ov,idx in itertools.product([1024,2048,4096,8192,16384],([512,2048,4096,8192] if mode=='all' else [512,2048,4096] if mode=='exact' else [512]),[0,.65],[False,True]):
   e=predict(n,l,r,row,enc,tail,mode,'test',ov,idx);grid.append(e)
   if e['fit']:tmp.append(e)
  if tmp:best.append(min(tmp,key=lambda x:x['total1024_s']))
  if l==r and l in ('u','m') and row==144:
   for prof,enc,(ov,idx,alias,hit,uf) in itertools.product(profiles,[512,4096,8192],[(0,False,True,.15,False),(.65,False,True,.15,False),(.65,True,True,.15,False),(.65,False,False,.15,False),(.65,False,True,0,False),(.65,False,True,.15,True)]):
    ab.append(predict(n,l,r,row,enc,enc,mode,prof,ov,idx,alias,hit,unfused=uf))
 save('portfolio',grid);save('portfolio_best',best);save('portfolio_ablation',ab)
 print('v2',len(grid),sum(x['fit']for x in grid),len(best),len(ab))
 for e in ab:
  if e['first']=='u' and e['ov']==.65 and not e['idx'] and e['alias'] and e['plehit']==.15 and not e['unfused'] and e['B']==8192 and e['N']<262144 and (e['profile']=='test' or e['mode']=='exact'):
   print(e['N'],e['mode'],e['profile'],[round(e[k],3)for k in ['pp_RAM','pp_VRAM','pp_s','pp_tps','decode_hot','total1024_s']])
