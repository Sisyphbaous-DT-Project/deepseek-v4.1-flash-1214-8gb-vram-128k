from model import *
import csv,itertools as it
O=HERE/'results';O.mkdir(exist_ok=True)
def save(key,rows):
 with (O/(key+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def dump(key,v):(O/(key+'.json')).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')
def flat(m):
 r=m.report();d=r.pop('decode',{});return r|d
A=dict(ngl=0,batch=128,ubatch=128,ram_cache=6)
B={}
G=dict(ngl=18,ram_cache=9,gpu_cache=.50,gpu_prefill_share=.63,gpu_share=.15,batch=1024,ubatch=1024)
X=G|dict(superbatch=4096,gpu_prefill_share=.90,gpu_share=.30,pp_overlap=.83,overlap=.77,ram_cache=12,ram_free=23,ngl=18)
C=X|dict(expert_bpw=1.125,topk=4,ple_row=84,cpu_eff=.45,gpu_dot=105,gpu_dot8=420,gpu_dot64=900)
slow=dict(ssd_random=2.1,zipf=.2,retain=0,hot_fraction=.35,overlap=.30,pp_overlap=.35,cpu_eff=.52,cpu_dense=35,cpu_dense_batch=72,cpu_attn=55,extra_ms=23,sync_ms=.75,ram_cache=5,ple_amp=3)
fast=dict(ssd_random=3.12,zipf=.95,retain=.25,hot_fraction=.88,overlap=.83,pp_overlap=.84,cpu_eff=1.06,cpu_dense=57,cpu_dense_batch=165,cpu_attn=170,extra_ms=4,sync_ms=.18,ram_cache=9.0)
scenarios={'A':A,'B':B,'B-slow':slow,'B-fast':fast,'B-9P':dict(ssd_random=.743,ssd_4k=.113),'B-ext4':dict(ssd_random=3.048,ssd_4k=.128),'B-layer':dict(superbatch=4096),'G-layer':G|dict(superbatch=4096),'B-GPU':dict(gpu_prefill_share=.65,gpu_cache=.4),'B-onlyIO':dict(overlap=0,pp_overlap=0),'B-no-cache':dict(ram_cache=0),'B-M':dict(layout='m'),'B-Atomic':dict(layout='a'),'B-PLE':dict(ple_row=84),'G':G,'X':X,'C':C}
def run():
 dump('scenarios',scenarios);r=[]
 for label,p in scenarios.items():
  m=Model(**p);r.append(dict(case=label,**flat(m)));dump(label,dict(inputs=vars(m.c),result=m.report(detail=True)))
 save('compare',r);save('trace',Model().step(4096,trace=True)['layers'])
 contexts=[]
 for C0 in [2**i for i in range(11,21)]:
  for name,p in [('B',B),('fallback',dict(ngl=12,batch=128,ubatch=128)),('CPU',A),('f16-1',dict(ngl=1,ubatch=128)),('q8',dict(kv='q8_0')),('q4',dict(kv='q4_0')),('no_sparse',dict(sparse=False))]:
   m=Model(**p,context=C0,prompt=C0,output=0);contexts.append(dict(case=name,ctx=C0,**flat(m)))
 save('context',contexts)
 tasks=[]
 for n,y in [(128,128),(512,256),(1024,512),(2048,1024),(4096,1024),(8192,2048),(16384,2048),(32768,4096),(65536,4096),(131072,8192)]:
  for name,p in [('B',B),('slow',slow),('fast',fast),('G',G)]:
   w=align(n+y);m=Model(**p,prompt=n,output=y,context=w);tasks.append(dict(case=name,n=n,y=y,**flat(m)))
 save('tasks',tasks);inc=[]
 for n in [1,4,8,16,32,64,128,256,512,1024]:
  m=Model(past=4096,prompt=n);inc.append(dict(n=n,**m.prefill(warm=True),full_s=m.prefill(4096+n,0,True)['pp_s']))
 save('incremental',inc);pre=[]
 for b in [2**i for i in range(5,16)]:
  for z,r in [(0,0),(.6,.08),(.95,.25)]:
   us=sum(union(384,6,z,r,b));nbytes=us/384*115228016640
   x=Model(zipf=z,retain=r,prompt=b,context=max(8192,b));y=Model(zipf=z,retain=r,prompt=b,context=max(8192,b),**(X|dict(superbatch=max(1024,b))))
   pre.append(dict(B=b,z=z,r=r,unique=us,reuse=6*b/us,GB=nbytes/GB,ceiling_ssd3=3*GB*b/nbytes,hc2_MiB=b*2*4*5120*4/2**20,ub512_GB=x.prefill()['pp_GB'],ub512_tps=x.prefill()['pp_tps'],layer_tps=y.prefill()['pp_tps'],layer_fit=y.mem['fit']))
 save('prefill',pre);sens=[]
 for key,values in {'zipf':[0,.4,.6,.8,1,1.2],'hit_override':[0,.1,.2,.35,.5,.6,.7,.8,.9,1],'ram_cache':range(0,11,2),'ssd_random':[.74,1.5,2,2.4,2.85,3.1],'qd':[1,2,4,8,16],'overlap':[0,.35,.62,.9,1],'cpu_eff':[.4,.6,.8,1],'cpu_dense_batch':[60,125,200],'topk':[6,5,4,3,2,1],'gpu_share':[0,.25,.5,.75,1],'prefetch_recall':[0,.1,.3,.6],'ple_amp':[1,4,16],'gpu_prefill_share':[0,.25,.5,.75,1],'ubatch':[1,16,32,64,128,256,512,1024,2048],'expert_bpw':[1,1.125,1.25,1.5,1.58,2]}.items():
  for v in values:
   p={key:v}
   if key=='ubatch':p['batch']=v
   if key.startswith('gpu_'):p.update(gpu_cache=.35)
   sens.append(dict(key=key,value=v,**flat(Model(**p))))
 save('sensitivity',sens);spec=[]
 for k,a,u in it.product([1,2,3,4,5,8],[.4,.6,.75,.85,.95,1],[.25,.5,.75,.98]):
  m=Model(spec_len=k,accept=a,spec_union=u);d=m.report();spec.append(dict(k=k,accept=a,new_share=u,tokens=d['spec_tokens'],tps=d['spec_tps'],speedup=d['spec_tps']/d['decode_hot']))
 save('spec',spec);cap=[]
 for gb,z in it.product(range(2,25,2),[0,.4,.6,.8,1,1.2]):
  m=Model(ram_free=40,ram_cache=gb,zipf=z);d=m.step(4096);cap.append(dict(GiB=gb,alpha=z,hit=d['hit'],marginal_pp_GiB=(d['hit']-Model(ram_free=40,ram_cache=gb-2,zipf=z).step(4096)['hit'])*50,GB=d['ssd_B']/GB,tps=d['tps']))
 save('capacity',cap)
 grid=[]
 for free,g,ub,gcache,ram,shares in it.product([17.5,23,25],[0,1,12,17,19,21,23,25,27],[64,128,256,512,1024,2048],[0,.5,1],[4,8,12,16],[(0,0),(0,.6),(.25,.8)]):
  if (not gcache and any(shares)) or (not g and gcache) or (gcache and not any(shares)):continue
  m=Model(ram_free=free,ngl=g,batch=ub,ubatch=ub,ram_cache=ram,gpu_cache=gcache,gpu_share=shares[0],gpu_prefill_share=shares[1]);mem=m.mem
  if not mem['fit']:continue
  st=m.step(4096);pp=m.prefill();grid.append(dict(free=free,ngl=g,ubatch=ub,gpu_cache=gcache,ram_cache=mem['ram_cache_GiB'],share=shares[0],pp_share=shares[1],ram=mem['ram_GiB'],vram=mem['vram_GiB'],pp=pp['pp_tps'],decode=st['tps'],task_s=pp['pp_s']+1023*st['critical_s'],hit=st['hit']))
 grid.sort(key=lambda row:row['task_s']);save('grid',grid);front=[]
 for free in [17.5,23,25]:
  for tier in [False,True]:
   peak=-1
   for row in sorted([r for r in grid if r['free']==free and bool(r['gpu_cache'])==tier],key=lambda r:(-r['decode'],-r['pp'])):
    if row['pp']>peak:front.append(row);peak=row['pp']
 save('pareto',front);print('feasible grid entries',len(grid),'front',len(front))
if __name__=='__main__':run()
