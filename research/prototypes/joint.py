"""Shared-history and grouped expert staging. Conditional model; costs are NOT benchmarks."""
from long import *
import itertools,functools
cache=functools.lru_cache(None)
@cache
def model(t):return Model(layout=t)
@cache
def uniq(b):return sum(union(384,6,.6,.08,b))
@cache
def assets(pair,row):
 a=model(pair[0]);z=model(pair[1]);data=a.rows[:20]+z.rows[20:];total=sum(s*384+d for s,d,n,r in data)+a.emb+z.out+row*768022850+max(a.h['overhead'],z.h['overhead']);return data,total
@cache
def serve(tag,N,group,which,tail_idx,overlap,ioamp,compact_indices,prof):
 ex,dense,att,bw=profiles[prof];m=model(tag);ss=io=gp=pc=read=0.;u=512
 if which=='all':start=0
 elif which=='exact':start=max(0,N-2560)
 elif which=='short':start=max(0,N-140)
 else:raise ValueError(which)
 layers=m.rows;ii=range(0,20) if tail_idx==0 else range(20,40)
 # Average effective MAC rates of complete routed projections, including unpack and activation.
 for p in range(start,N,group):
  b=min(N-p,group);U=uniq(b);mean=p+(b+1)/2;sub=math.ceil(b/u)
  for i in ii:
   s,d,n,_=layers[i];r=2 if i<20 else 1
   idx=mean/r if i in (2,8,14,20,24,28,32,36) else 0
   if compact_indices and i>20:idx=min(idx,16384)
   # Layer 20's shared projection is paid in full separately for positions omitted here.
   mac=(2*64*512*(128+(min(512,mean/r) if i>=2 else 0))+idx*128*32)*b
   traffic=32*5120*4*b+640*1024*b+idx*256*sub+d
   dk=max((n*b/dense+mac/att)/GB,traffic/GB/155);dc=d/12.4/GB
   ei=s*U*ioamp/bw/GB;ep=s*U/12.4/GB
   # Reduce throughput for small verification-style batches.
   sat_rate=ex*min(1,.30+.70*min(1,(6*b/U)/16));ek=max(3*5120*2304*6*b/sat_rate/GB,s*U/155/GB)
   sm=ei+ep+ek;mx=max(ei,ep,ek);pipe=mx+(sm-mx)/max(1,U/8)
   ss+=dk+dc+overlap*pipe+(1-overlap)*sm+.00032*sub
   gp+=dk+ek;pc+=dc+ep;io+=ei;read+=s*U*ioamp
  ss+=.004*sub
 return ss,io,gp,pc,read
@cache
def dec(tag,N,cache_gib,concat,hot,kv):
 a=Model(layout=tag,ngl=21,context=N,ram_cache=cache_gib,concat=concat,zipf=hot,kv=kv,ubatch=128,batch=128)
 v=a.step(N,trace=True);end=v['critical_s']-sum(r['critical_s'] for r in v['layers']);return a,v,end

def calc(N,enc,tail,mode,pair,row,ov,compact,prof='test',protected=8,kv='f16',hot=.60):
 a,z=model(pair[0]),model(pair[1]);data,disk=assets(pair,row);ex,dense,att,bw=profiles[prof]
 # Producer always full. Retained suffix starts after a 128-aligned projected prefix in this 2^k sweep.
 tailn=N if mode=='all' else min(N,2560 if mode=='exact' else 140);omitted=N-tailn
 x=serve(pair[0],N,enc,'all',0,ov,1.002,compact,prof);y=serve(pair[1],N,tail,mode,1,ov,1.002,compact,prof)
 # Conservative allowance of 10M MAC per omitted position for independent norm/projection/packing.
 shared=omitted*10e6/GB/dense+math.ceil(omitted/enc)*.02/12.4
 # Layer 20 input state (4 channels + mixing) carried across encoder groups; candidates reused only for live queries.
 ple=N*48*(4096+row-math.gcd(4096,row))*.85/GB;pe=ple/.117
 ed=max(s for s,d,n,r in data)*16;maxgroup=max(enc,min(tail,tailn));scratch=a.budget(N)['workspace_each_MiB']*2**20
 acts=maxgroup*(11*5120*4+72+96+192+512*4+2048*4)
 vm=(acts+ed+scratch+max(a.out,z.out,max(d for s,d,n,r in data))+a.budget(N)['kv_MiB']*2**20)/G+.70
 # Retain 2560 boundary positions on host. Never stage the entire N-row activation matrix.
 retained=0 if not omitted else tailn*(5120*4*4+16);host=(sum(d for s,d,n,r in data)+a.emb+z.out+ed+retained)/G+2.3
 move=retained/GB*(1/11.5+1/12.4);sec=x[0]+y[0]+shared+move+pe+.010
 # Full-cache overwrite avoided. Decoder hot cache approximate per half; different tag proxy needs separate trace.
 am,da,ea=dec(pair[0],N,protected,0,hot,kv);zm,dz,ez=dec(pair[1],N,protected,0,hot,kv)
 ds=sum(t['critical_s'] for t in da['layers'][:20]+dz['layers'][20:])+ez
 dvm=zm.mem['vram_GiB'];dhost=am.mem['ram_GiB'];reserve=298391957504-disk
 gate=reserve>=25*G and max(dvm,vm)<=4.95 and max(host,dhost)<=15.000001 and am.mem['fit'] and zm.mem['fit']
 return dict(N=N,pair=pair,PLE=row,enc=enc,tail=tail,mode=mode,overlap=ov,candidate_gather=compact,profile=prof,storage_GB=disk/GB,free_GiB=reserve/G,pp_RAM=host,pp_GPU=vm,d_RAM=dhost,d_GPU=dvm,fit=gate,expert_GB=(x[4]+y[4])/GB,PLE_GB=ple,io_s=x[1]+y[1]+pe,gpu_s=x[2]+y[2]+shared,pcie_s=x[3]+y[3]+move,shared_s=shared,pp_s=sec if gate else None,pp_tps=N/sec if gate else None,warm_decode=1/ds if gate else None,total1024_s=sec+1023*ds if gate else None)
def save(name,rows):
 with (D/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 rows=[];best=[];modes=['all','exact','short'];weights=[('uu',144),('mm',144),('aa',84),('qq',176),('qq',144),('qq',84),('uu',84),('um',144),('mu',144),('uq',144),('qu',144)]
 for N,(pair,row),mode in itertools.product([65536,131072,262144],weights,modes):
  tmp=[]
  for enc,tail,ov,idx in itertools.product([1024,2048,4096,8192,16384],([512,2048,4096,8192] if mode=='all' else [512,2048,4096] if mode=='exact' else [512]),[0,.65],[False,True]):
   r=calc(N,enc,tail,mode,pair,row,ov,idx);rows.append(r)
   if r['fit']:
    assert r['pp_s']>=max(r['gpu_s'],r['io_s'],r['pcie_s'])-1e-6;tmp.append(r)
  if tmp:best.append(min(tmp,key=lambda x:x['total1024_s']))
 save('joint',rows);save('joint_best',best)
 ab=[]
 for N,mode,(pair,row),prof in itertools.product([65536,131072,262144],modes,weights,profiles):
  for enc,tail,ov,idx in [(512,512,0,False),(8192,8192,0,False),(512,512,.65,False),(8192,8192,.65,False),(8192,8192,.65,True),(4096,4096,.65,True)]:
   ab.append(calc(N,enc,tail,mode,pair,row,ov,idx,prof))
 save('joint_ablation',ab);print('grid',len(rows),'passing',sum(r['fit'] for r in rows),'ablation',len(ab))
 for r in best:
  if r['pair'] in ('uu','mm','mu','um') and r['mode']!='short' and r['PLE']==144:print(r['N'],r['pair'],r['mode'],r['enc'],r['tail'],*[round(r[k],3) for k in ('storage_GB','expert_GB','pp_GPU','pp_tps','warm_decode','total1024_s')])
