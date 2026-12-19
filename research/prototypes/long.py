"""Experimental all-GPU layer streaming for full top6. No inference. SI rates in GMAC/s and GB/s."""
from pathlib import Path
import json,csv,math,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent/'simulations'));from model import Model,Gi,GB,union
m=Model();G=2**30
# Conservative full-width workspace on top of activation state. Whole sequence capped at 128K in this experiment.
def estimate(N,B,ex,dense,att,bw,mode='gpu',overlap=.65,ple_bw=.117):
 assert N%B==0
 u=min(512,B);layers=m.rows;U=sum(union(384,6,.6,.08,B));slots=16*max(s for s,*_ in layers)
 # Hold all persistent KV on GPU, stage only this layer's matrices. F32: hc4+norm1+sum1+up to 5 pending expert results.
 gpu_side=11*5120*4*B;plan=B*(6*12+4*(4+4+16)+48*4);scratch=m.budget(N)['workspace_each_MiB']*2**20
 gbase=m.budget(N)['kv_MiB']*2**20+max(m.out,max(d for s,d,n,r in layers))+slots+scratch+.70*G
 extra_host=(4*5120*4*B if mode=='host' else 0);vm=(gpu_side+plan-extra_host+gbase)/G
 hm=(m.dense+m.emb+slots+extra_host+plan)/G+2.3
 # A second transfer if residual state is spilled: keep all four streams on host between layers.
 hc=(4*5120*4*B*40 if mode=='host' else 0);ex_bytes=m.ex*U/384*1.002;ple=B*.85*202752
 # No predicted reads. Stage dense each layer. For each layer: dense + attention then overlap expert tiles.
 seconds=0;disk=0;gput=0;pci=0;dram=0
 for p in range(0,N,B):
  end=p+B;mean=p+(B+1)/2;ioe=ex_bytes/bw/GB;pep=ple/ple_bw/GB;disk+=ioe+pep
  # Input/output HC, two passes over staged activations and worst-case out-of-order slot read/write.
  hcost=hc/GB*(1/12.4+1/11.5);pci+=hcost;seconds+=pep+hcost
  for i,(s,d,n,r) in enumerate(layers):
   r=2 if i<20 else 1;idx=mean/r if i in (2,8,14,20,24,28,32,36) else 0
   # full key index scan, sparse selected attention; 4 streams read/write twice, 6 EP results wr/rd
   mac=(2*64*512*(128+(min(512,mean/r) if i>=2 else 0))+idx*128*32)*B
   traffic=(32*5120*4*B+640*1024*B+idx*256*(B/u)+d)
   dk=max((n*B/dense+mac/att)/GB,traffic/GB/155);dc=d/12.4/GB
   ei=s*U*1.002/bw/GB;ep=s*U/12.4/GB;ek=max(m.ew*6*B/ex/GB,s*U/155/GB)
   serial=ei+ep+ek;mx=max(ei,ep,ek);stage=mx+(serial-mx)/max(1,U/8)
   seconds+=dk+dc+overlap*stage+(1-overlap)*serial+.00032*(B/u)
   dram+=traffic+s*U;gput+=dk+ek;pci+=dc+ep
  seconds+=.008*(B/u)
 seconds+=m.out/GB*(1/12.4+1/155)+.005
 fit=vm<=4.95 and hm<=15
 return dict(N=N,B=B,mode=mode,expert_GMAC=ex,dense_GMAC=dense,attn_GMAC=att,ssd_GBs=bw,passes=N//B,expert_GB=ex_bytes*N/B/GB,ple_GB=ple*N/B/GB,host=hm,vram=vm,fit=fit,ssd_s=disk,gpu_s=gput,pcie_s=pci,min_s=max(disk,gput,pci),tps=N/seconds if fit else None,seconds=seconds if fit else None)
profiles={'cautious':(270,650,350,2.15),'test':(850,1550,1100,2.85),'stretch':(1700,2600,2300,3.1)}
if __name__=='__main__':
 out=[]
 for N in [4096,65536,131072]:
  for k,r in profiles.items():
   for B in (512,1024,2048,4096,8192,16384,32768):
    if B>N:continue
    for mode in ['gpu','host']:out.append(dict(case=k,**estimate(N,B,*r,mode)))
   opts=[x for x in out if x['case']==k and x['N']==N and x['fit']];best=min(opts,key=lambda x:x['seconds']);print(N,k,best['B'],best['mode'],round(best['vram'],3),round(best['host'],3),round(best['tps'],2),round(best['seconds'],2),[round(best[i],1) for i in ['ssd_s','gpu_s','pcie_s']]);assert all(x['min_s']<=x['seconds'] for x in opts)
 with (D/'long.csv').open('w',newline='') as f:w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
