"""Conditional single-stream estimator. Pure Python 3.10+. Bytes internally, rates decimal, capacities GiB."""
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import json,math,argparse
HERE=Path(__file__).resolve().parent;DATA=HERE.parent/'data'; Gi=2**30;GB=10**9
read=lambda p:json.loads(p.read_text(encoding='utf8'))
P=read(HERE/'profile.json')
def align(n,a=256):return math.ceil(n/a)*a
def sat(x):return min(1,max(0,x))
@lru_cache(None)
def shape(tag):
 h=read(DATA/(tag+'-layout.json'));ts=[x for i in range(len(h['files'])) for x in read(DATA/(tag+str(i+1)+'.json'))['tensors']];layers=[]
 for l,r in enumerate(h['layers']):
  t=[x for x in ts if x['name'].startswith('blk.%d.'%l) and '_exps.' not in x['name']]
  layers.append((r,sum(x['span'] for x in t),sum(math.prod(x['shape']) for x in t)))
 return h,layers
@lru_cache(None)
def routing(e,k,z):
 # Marginal inclusion probabilities, water-filled power law, NOT sequential Zipf draws.
 assert 0<k<=e and z>=0
 w=[(i+1)**(-z) for i in range(e)];n=0
 while n<k:
  m=(k-n)/sum(w[n:])
  if w[n]*m<=1:break
  n+=1
 return tuple([1.]*n+[v*m for v in w[n:]])
def mass(v,frac):
 x=len(v)*sat(frac);j=int(x);return sum(v[:j])+(x-j)*(v[j] if j<len(v) else 0)
@lru_cache(8192)
def union(e,k,z,r,b):return tuple(1-(1-p)*(1-(1-r)*p)**(b-1) for p in routing(e,k,z))
class Model:
 def __init__(self,**kw):
  if set(kw)-P.keys():raise ValueError(set(kw)-P.keys())
  c=self.c=SimpleNamespace(**(P|kw)); h,ls=shape(c.layout);self.h=h;self.b=h['bytes'];self.g=max(0,c.layers+1-c.ngl);self.u=min(c.ubatch,c.batch,c.context);self.window=c.superbatch or self.u
  assert c.layers>0 and self.window>=self.u>0 and c.qd>=1 and c.context>0 and c.ngl>=0 and c.topk>0
  assert 0<=c.prefetch_recall<=1 and 0<c.prefetch_precision<=1 and 0<=c.retain<=1 and 0<=c.hot_fraction<=1 and 0<=c.gpu_share<=1 and 0<=c.gpu_prefill_share<=1
  for key in ['batch','ubatch','context','prompt','layers','experts','topk','cpu_cores','hidden','intermediate','qd','past','output','superbatch','ngl','spec_len']:
   val=getattr(c,key)
   if type(val)!=int or val<0: raise ValueError(key)
  for key in ['ram_GBs','gpu_GBs','h2d','d2h','ssd_seq','ssd_random','ssd_4k','sustained','cpu_eff','cpu_cores','cpu_dense','cpu_dense_batch','cpu_attn','gpu_attn','gpu_dot','gpu_dot8','gpu_dot64','gpu_dense','gpu_dense_batch','hidden','intermediate','prompt']:
   if getattr(c,key)<=0:raise ValueError(key)
  for key in ['ram_cache','gpu_cache','expert_bpw','ple_row','host_misc','host_margin','gpu_misc','gpu_margin','sync_ms','extra_ms','latency_ms','graph_scale','draft_s']:
   if getattr(c,key)<0:raise ValueError(key)
  for key in ['cache_eff','ple_reuse','overlap','pp_overlap','accept','spec_union']:
   if not 0<=getattr(c,key)<=1:raise ValueError(key)
  if c.topk>c.experts or c.context>1048576 or c.amp<1 or c.dense_scale<=0:raise ValueError('shape/amp')
  if c.hit_override is not None and (not 0<=c.hit_override<=1 or (c.hit_override>0 and c.gpu_cache+c.ram_cache==0)):raise ValueError('external hit scenario')
  self.hypothetical=(c.layers,c.experts,c.hidden,c.intermediate)!=(40,384,5120,2304)
  self.ew=3*c.hidden*c.intermediate;self.rows=[];self.ple=c.ple_row or self.b['ple']//768022850
  for i in range(c.layers):
   r,d,n=ls[i%len(ls)];s=self.ew*c.expert_bpw/8 if c.expert_bpw else r['expert']*self.ew/(3*5120*2304)
   rate=3/sum(1/c.cpu_dot.get(r[x+'_q'],c.cpu_dot['other']) for x in ['gate','up','down']) if not c.expert_bpw else c.cpu_dot['other']
   self.rows.append((s,d*c.dense_scale,n,rate))
  self.ex=sum(x[0] for x in self.rows)*c.experts;self.out=(self.b['output']+20480)*c.dense_scale;self.dense=sum(x[1] for x in self.rows)+self.out;self.emb=self.b['token']*c.dense_scale
  self.disk=self.ex+self.dense+self.emb+self.ple*768022850+h['overhead'];self.kvsize={'f16':2,'bf16':2,'q8_0':34/32,'q4_0':18/32}[c.kv]
  self.mem=self.budget(c.context);self.cache=self.mem['ram_cache_GiB']+self.mem['gpu_cache_GiB'];self.cfrac=min(1,self.cache*Gi*c.cache_eff/self.ex);self.vfrac=min(1,self.mem['gpu_cache_GiB']*Gi*c.cache_eff/self.ex)
  self.ssd=min(c.ssd_random,c.ssd_seq, (self.ex/c.experts/c.layers/3/GB)*c.qd/(c.latency_ms/1000+self.ex/c.experts/c.layers/3/GB/c.ssd_seq))
  self.small=min(c.ssd_4k,4096/GB*c.qd/(c.latency_ms*.001));self.threads=min(1.18,(c.cpu_cores/8)**0.62)
 def budget(self,C):
  c=self.c;u=min(C,self.u);v=c.ngl>0 or c.gpu_share>0 or c.gpu_prefill_share>0 or c.gpu_cache>0
  src=[i for i in [2,8,14,20] if i<c.layers];frac=sum(i>=self.g for i in src)/max(1,len(src));gfrac=max(0,c.layers-self.g)/c.layers
  state={i:(10240 if i<20 else 6144) for i in src}
  raw=c.layers*align(min(C,128+u))*512*self.kvsize;hist=len(src)*align(C)*640*self.kvsize;kv=raw+hist+sum(state.values());gkv=raw*gfrac+hist*frac+sum(t for i,t in state.items() if i>=self.g)
  # Planning envelope: one full concatenation + two FP16 mask-equivalents, tile, activation pool. Not a ggml allocator trace.
  tile=max(1,min(u,max(64,int((64*2**20)/(4*C))//64*64)))
  scratch=(512*self.kvsize*C+4*C*(tile+u)+u*(4*c.hidden*4*4+64*512*4*2))*c.graph_scale
  if not c.sparse:scratch+=4*C*u*64
  act=(self.window if c.superbatch else 0)*((10+c.topk-1)*c.hidden*4+12*c.topk+4*24+48*4)
  dma=2*max(x[0] for x in self.rows)*min(8,c.qd);tier=c.gpu_share>0 or c.gpu_prefill_share>0 or c.gpu_cache>0
  gd=(self.out if c.ngl else 0)+sum(d for i,(_,d,_,_) in enumerate(self.rows) if i>=self.g)
  rg=(self.dense-gd+self.emb+kv-gkv+scratch+act+dma)/Gi+c.host_misc
  vg=(gd+gkv+(scratch if gfrac>0 or tier else 0)+(dma if tier else 0))/Gi+(c.gpu_misc if v else 0)
  ca=min(max(0,c.ram_free-c.host_margin-rg),c.ram_cache);va=c.gpu_cache
  return dict(fit=rg<=c.ram_free-c.host_margin and (not v or vg+va<=c.gpu_free-c.gpu_margin),kv_MiB=kv/2**20,gpu_kv_MiB=gkv/2**20,workspace_each_MiB=scratch/2**20,activation_MiB=act/2**20,dma_MiB=dma/2**20,dense_vram_GiB=gd/Gi,dense_host_GiB=(self.dense-gd+self.emb)/Gi,ram_cache_GiB=ca,gpu_cache_GiB=va,ram_GiB=rg+ca,vram_GiB=vg+va,free_host_GiB=c.ram_free-rg-ca,free_gpu_GiB=c.gpu_free-vg-va)
 def max_context(self):
  return max([0]+[2**i for i in range(10,21) if self.budget(2**i)['fit']])
 def hits(self,b,warm):
  c=self.c;v=union(c.experts,c.topk,c.zipf,c.retain,b);total=sum(v)
  def h(f):return c.hot_fraction*mass(v,f)/total+(1-c.hot_fraction)*f
  vh=h(self.vfrac) if warm else 0;both=h(self.cfrac) if warm else 0
  if b==1 and warm and c.hit_override is not None:both=sat(c.hit_override)
  return total,min(vh,both),both
 def step(self,pos,b=1,warm=True,pp=False,trace=False,head=True,verify=False,slowdown=1):
  c=self.c;u=min(b,self.u);sub=math.ceil(b/u);k=c.topk;unique,vh,hit=self.hits(b,warm);miss=1-hit
  if verify and c.spec_union>0: unique=min(c.experts,k*(1+(b-1)*c.spec_union))
  call_vh=self.hits(1,warm)[1];frac=c.gpu_prefill_share if pp else c.gpu_share
  gpu=vh+(1-vh)*frac;cpu=1-gpu;gc=call_vh+(1-call_vh)*frac;cc=1-gc
  recall=0 if pp else c.prefetch_recall;waste=recall*(1/c.prefetch_precision-1);ov=c.pp_overlap if pp else c.overlap
  t={x:0. for x in ('ssd_B','ram_read_B','ram_write_B','pcie_B','vram_read_B','io_s','cpu_s','gpu_s','pcie_s','dense_s','attn_s','router_s','cpu_expert_s','gpu_expert_s','sync_s','serial_s','critical_s','useful_prefetch_B','waste_B')};logs=[]
  def add(**kw):
   for key,val in kw.items():t[key]+=val
  t.update(h2d_B=0.,d2h_B=0.,kv_write_B=0.,vram_write_B=0.)
  # HC boundary and output logits copied to host, before device-specific extra edges.
  hcross=4*4*c.hidden*b if c.ngl>0 else 0;lcross=129280*4*(b if verify else 1) if head and c.ngl else 0
  boundary=hcross/GB/c.h2d+lcross/GB/c.d2h
  add(h2d_B=hcross,d2h_B=lcross,pcie_B=hcross+lcross,pcie_s=boundary,critical_s=boundary,serial_s=boundary,ram_read_B=hcross,ram_write_B=lcross,vram_read_B=lcross,vram_write_B=hcross)
  # Dense final head is needed once unless logits for all positions are requested.
  for i,(size,d,n,rate) in enumerate(self.rows):
   dev=i>=self.g;bw=c.gpu_GBs if dev else c.ram_GBs;fast=sat(math.log2(u)/4)
   dense_rate=(c.gpu_dense+(c.gpu_dense_batch-c.gpu_dense)*fast if dev else (c.cpu_dense+(c.cpu_dense_batch-c.cpu_dense)*fast)*self.threads)
   dt=max(d*sub/GB/bw,n*b/GB/dense_rate);router=dt*min(1,c.hidden*c.experts*4/d)
   ratio=2 if 2<=i<20 else 1;hist=0 if i<2 else math.ceil(pos/ratio)
   concat=2*c.concat*hist*512*self.kvsize*sub;idx=hist if i in (2,8,14,20,24,28,32,36) else 0
   # Conservative full index scan, attention sparse if enabled. Keys are head-shared.
   rows=min(pos,128)+(min(512,hist) if c.sparse else hist);mac=2*rows*512*64+idx*128*32
   traffic=concat+idx*128*self.kvsize*sub+rows*512*self.kvsize*b
   at=max(traffic/GB/bw,mac*b/GB/(c.gpu_attn if dev else c.cpu_attn*self.threads))
   dense=dt+at;dense_bytes=d*sub+traffic-concat/2
   kvw=(512*b+(640*b/ratio if i in [2,8,14,20] else 0))*self.kvsize
   add(kv_write_B=kvw,ram_write_B=0 if dev else kvw,vram_write_B=(kvw+concat/2 if dev else 0))
   use=size*unique;rd=use*miss*c.amp;io=rd*(1+waste)/GB/self.ssd/slowdown
   # CPU sink and GPU experts split assignments. PCIe activations per participating side, no transfer on VRAM hits.
   h2d=use*(gpu-vh);a=4*c.hidden*b if (dev and cpu>0) or (not dev and gpu>0) else 0
   if i==self.g and i>2 and i not in (8,14,20):h2d+=hist*512*self.kvsize*sub
   add(h2d_B=h2d+a,d2h_B=a,vram_write_B=h2d+a)
   upload=h2d/GB/c.h2d;actio=a/GB*(1/c.h2d+1/c.d2h);pci=upload+actio
   ops=self.ew*k*b/GB;reuse=min(u,b*k/unique)
   cr=rate*c.cpu_eff*self.threads*(1+(c.cpu_batch_gain-1)*sat((reuse-1)/3))
   gr=c.gpu_dot+(c.gpu_dot8-c.gpu_dot)*sat((reuse-1)/7)+(c.gpu_dot64-c.gpu_dot8)*sat((reuse-8)/56)
   ct=max(ops*cc/cr,use*cpu/GB/c.ram_GBs);gt=max(ops*gc/gr,use*gpu/GB/c.gpu_GBs)
   sync=c.sync_ms/1000*sub;serial=io+ct+gt+pci
   # Predict inside dense time, then overlap only residual I/O. Finite equal tiles pay pipeline fill/drain.
   hidden=min(rd*recall/GB/self.ssd/slowdown,dense) if i>0 else 0
   stages=[io-hidden,ct,gt,upload];tiles=max(1,unique);pipe=max(stages)+(sum(stages)-max(stages))/tiles
   path=dense+actio+(1-ov)*sum(stages)+ov*pipe+sync
   add(ssd_B=rd*(1+waste),ram_read_B=(0 if dev else dense_bytes)+use*cpu+h2d+a,ram_write_B=rd*(1+waste)+a+(0 if dev else concat/2),pcie_B=h2d+2*a,vram_read_B=use*gpu+(dense_bytes if dev else 0),io_s=io,cpu_s=ct+(0 if dev else dense),gpu_s=gt+(dense if dev else 0),pcie_s=pci,dense_s=dt-router,router_s=router,attn_s=at,cpu_expert_s=ct,gpu_expert_s=gt,sync_s=sync,serial_s=dense+serial+sync,critical_s=path,useful_prefetch_B=rd*recall,waste_B=rd*waste)
   if trace:logs.append(dict(layer=i,expert_B=size,logical_B=use,ssd_B=rd*(1+waste),dense_s=dt,attn_s=at,io_s=io,cpu_expert_s=ct,gpu_expert_s=gt,pcie_s=pci,critical_s=path))
  if head:
   hd=c.ngl>0;dt=max(self.out/GB/(c.gpu_GBs if hd else c.ram_GBs),self.h['parameters']['output']/GB/(c.gpu_dense if hd else c.cpu_dense*self.threads))
   logits=b if verify else 1;dt*=logits
   add(cpu_s=0 if hd else dt,gpu_s=dt if hd else 0,ram_read_B=0 if hd else self.out*logits,vram_read_B=self.out*logits if hd else 0,dense_s=dt,critical_s=dt,serial_s=dt)
  ple=48*b*(4096+self.ple-math.gcd(self.ple,4096))*(1-c.ple_reuse)*c.ple_amp;pe=ple/GB/self.small/slowdown;extra=c.extra_ms*.001*sub
  add(ssd_B=ple,ram_read_B=(self.emb/129280+48*self.ple)*b,ram_write_B=ple,io_s=pe,sync_s=extra,serial_s=extra+pe,critical_s=extra+pe)
  floor=max(t['io_s'],t['cpu_s'],t['gpu_s'],t['pcie_s'],(t['ram_write_B']+t['ram_read_B'])/GB/c.ram_GBs,(t['vram_read_B']+t['vram_write_B'])/GB/c.gpu_GBs)
  t['critical_s']=max(floor,t['critical_s']);t['serial_s']=max(floor,t['serial_s']);t.update(unique_per_layer=unique,hit=hit,vhit=vh,ple_B=ple,ple_s=pe,perfect_s=floor,tps=b/t['critical_s'],bottleneck=max(['io_s','cpu_s','gpu_s','pcie_s'],key=t.get))
  if trace:t['layers']=logs
  return t
 def prefill(self,n=None,past=None,warm=False):
  c=self.c;n=c.prompt if n is None else n;past=c.past if past is None else past
  if n<1 or past<0:raise ValueError('invalid prompt/past')
  # Composite midpoint integration over full microbatches, exact cold first and last partial.
  left=n;at=past;groups=[]
  def take(b,times=1):
   nonlocal left,at,warm
   groups.append((b,times,at+b*(times-1)/2+b,warm,left==b*times));left-=b*times;at+=b*times;warm=True
  take(min(left,self.window));count=left//self.window
  while count:
   m=min(max(1,count-1),max(1,math.ceil((n//self.window)/12)));take(self.window,m);count-=m
  if left:take(left)
  sec=io=ple=0
  for b,m,end,hot,last in groups:
   s=self.step(end,b,hot,True,head=last and m==1);sec+=s['critical_s']*m;io+=s['ssd_B']*m;ple+=s['ple_B']*m
   assert not last or m==1
  return dict(pp_s=sec,pp_tps=n/sec,pp_GB=io/GB,pp_ple_GB=ple/GB,pp_steps=sum(x[1] for x in groups))
 def report(self,detail=False):
  c=self.c;at=c.past+c.prompt
  result=dict(disk_GB=self.disk/GB,disk_GiB=self.disk/Gi,max_ctx_grid=self.max_context(),**self.mem,used_ctx_ok=at+c.output<=c.context and (not c.spec_len or (at+c.spec_len+1<=c.context and c.spec_len+1<=self.u)),shape_proxy=self.hypothetical,custom_schedule=bool(c.superbatch),external_hit=c.hit_override is not None)
  if not result['fit'] or not result['used_ctx_ok']:return result
  pp=self.prefill();warmpp=self.prefill(warm=True);d=self.step(at,trace=detail);cold=self.step(at,warm=False);mean=self.step(at+max(0,c.output-1)/2)
  # Price all verification positions, including rejected tokens. spec_union=0 selects the route model.
  count=sum(c.accept**i for i in range(c.spec_len+1));verify=self.step(at+c.spec_len,c.spec_len+1,verify=True) if c.spec_len else d
  cycle=verify['critical_s']+(c.draft_s if c.spec_len else 0);load=c.cold_init_s+(self.dense+self.emb)/GB/c.ssd_seq
  # If prefill did not populate a requested GPU tier, budget its initial promotion separately.
  seed=self.mem['gpu_cache_GiB']*Gi/GB/c.h2d
  return result|dict(**pp,ttft_cold_s=pp['pp_s']+load+seed,ttft_hot_s=warmpp['pp_s'],decode_cold=cold['tps'],decode_hot=d['tps'],decode_sustained=self.step(at,slowdown=c.sustained)['tps'],task_hot_s=warmpp['pp_s']+max(0,c.output-1)*mean['critical_s'],task_cold_s=load+seed+pp['pp_s']+max(0,c.output-1)*mean['critical_s'],spec_tokens=count,spec_tps=count/cycle,spec_read_GB=verify['ssd_B']/GB,spec_verify_s=verify['critical_s'],decode=d)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--profile',type=Path);a.add_argument('--set',action='append',default=[]);a.add_argument('--trace',action='store_true');a.add_argument('--save',type=Path);args=a.parse_args();p=read(args.profile) if args.profile else {}
 for pair in args.set:
  key,value=pair.split('=',1)
  try:p[key]=json.loads(value)
  except json.JSONDecodeError:p[key]=value
 t=Model(**p);j=json.dumps({'inputs':vars(t.c),'result':t.report(args.trace)},indent=2);print(j)
 if args.save:args.save.write_text(j+'\n',encoding='utf8')
