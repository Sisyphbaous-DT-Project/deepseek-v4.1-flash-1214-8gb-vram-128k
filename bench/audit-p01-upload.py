"""核对每段 Top-6 全 GPU 归属、逻辑专家数和权重实际上传量。"""
from pathlib import Path
import argparse
import runpy,json
m=runpy.run_path(str(Path(__file__).with_name("audit-1214.py")))
def info(path):
 raw=(path/'server.log').read_text(errors='replace').split('| new prompt,')[-1]
 src=m['parse_rows'](raw,'[ssd_cpu_prefill_sources]')
 union=m['parse_rows'](raw,'[ssd_prefill_union]')
 sched=m['parse_rows'](raw,'[ssd_cpu_prefill_schedule]')
 assert len(src)==len(union)==len(sched)>0
 fields="ram_gpu_experts ssd_gpu_experts vram_experts vram_routes ram_gpu_routes ssd_gpu_routes ram_gpu_upload_bytes ssd_gpu_upload_bytes ssd_bytes ram_bytes gpu_worker_us gpu_read_wait_us gpu_dma_us".split()
 sums={f:sum(float(r[f]) if f.endswith('_us') else int(r[f]) for r in src) for f in fields}
 assert all(s['rule']=='ordered_gpu' for s in sched)
 for r,u in zip(src,union):
    assert r['layer']==u['layer']
    assert sum(int(r[p+'_routes']) for p in ('vram','ssd_gpu','ram_gpu'))==int(u['live'])
    assert sum(int(r[p+'_experts']) for p in ('vram','ssd_gpu','ram_gpu'))==int(u['union'])
 sums['payload']=sums['ram_gpu_upload_bytes']+sums['ssd_gpu_upload_bytes']
 sums['calls']=len(src)
 sums['run']=path.name
 return sums
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('runs',nargs='+',type=Path)
 p.add_argument('--out',required=True,type=Path)
 args=p.parse_args()
 rows=[info(root) for root in args.runs]
 for r in rows:print(r['run'][-6:],r['calls'],r['payload'],r['ssd_bytes'])
 with args.out.open('x') as out:
    json.dump(rows,out,indent=2)
    out.write('\n')
