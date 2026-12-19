"""Check the theoretical research package. No inference, third-party service or hardware tests."""
from pathlib import Path
import csv,hashlib,json,math,subprocess,sys,re
from urllib.parse import unquote
D=Path(__file__).resolve().parent;root=D.parent
stats={};tests=[]
def read(file):
    with (D/(file+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(p,*args):
    fp=root/p;call=[sys.executable,'-B','-X','utf8',fp.name,*args]
    r=subprocess.run(call,cwd=fp.parent,capture_output=True,encoding='utf8',errors='replace')
    if r.returncode:raise RuntimeError(str(call)+'\n'+r.stdout+'\n'+r.stderr)
    tests.append(dict(script=p,args=args,exit=r.returncode,output_sha256=hashlib.sha256(r.stdout.encode()).hexdigest()));print('OK',p,flush=True)

def main():
    assert __debug__
    for f,count in dict(grid=1440,ablation=672,variable=180,stress=120,decode=1620,bounds=144,historical=6,reuse=704,fences=54,regret=3,combined=216,trace_bridge=90,trace_means=30).items():
        rows=read(f);assert len(rows)==count,(f,len(rows));stats[f]=len(rows)
    for row in read('combined'):
        f=lambda k:float(row[k]);assert f('peakRAM')<=15.00001 and f('peakVRAM')<=4.95
        assert abs(f('N')/f('pp_tps')-f('pp_s'))<1e-6
        assert abs(f('ttft')+f('switch')+32/f('cold_tok_s')+991/f('steady_tok_s')-f('task_s'))<1e-6
        if f('N')==131072 and f('K')==8 and f('fence')==3 and row['tag']=='u' and row['profile']=='mid':
            assert abs(f('pp_s')-1270.84)<.01 and abs(f('task_s')-1924.23)<.01
    r=read('trace_bridge');assert len({z['hash'] for z in r})==15
    for z in r:
        assert float(z['time'])<=float(z['time_charged'])+1e-8
        if z['rule']=='guard' and z['scenario']=='iid':assert int(z['rec'])==0
    assert sum(z['hash']=='True' for z in read('historical'))==3
    assert sum(z['fit']=='True' for z in read('grid'))==1160 and sum(z['fit']=='True' for z in read('reuse'))==674
    assert abs(max(float(x['saved'])for x in read('variable')+read('stress'))-8.161597)<1e-4
    run('theory/check.py')
    for name,args in [('wave-05/spec/sim.py',['--check']),('wave-07/legacy-cache/sim.py',['--self-test']),('wave-07/legacy-core/core_math.py',['--check']),('wave-07/legacy-draft/sim.py',['--check']),('wave-07/check/recalc.py',[])]:run('agents/'+name,*args)
    if '--full' in sys.argv:
        run('agents/wave-07/legacy-cache/sim.py','--check')
        files=list(D.glob('*.csv'));before={x:digest(x) for x in files}
        for name in ('search','decode','hit_bounds','reuse','fences','combined','trace_bridge','check'):run('theory/'+name+'.py')
        changes=[x.name for x,h in before.items() if h!=digest(x)];assert not changes,changes
    docs=[next(root.glob(str(n)+'-*.md')) for n in range(26,30)]
    files=docs+list(D.glob('*.py'))+list(D.glob('*.csv'))+[D/'checks.json']
    links=0
    for doc in docs:
        for ref in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf8')):
            if ref.startswith(('http:', 'https:', '#')):continue
            p=root/unquote(ref.split('#')[0]);assert p.is_file(),(doc.name,ref);links+=1
    for n in ('05','06','07'):
        files.extend(p for p in (root/'agents'/('wave-'+n)).glob('*/*')if p.is_file() and p.suffix in {'.py','.md','.json','.csv'})
    assert len([x for x in files if x.name=='report.md'])==12
    files.extend([root/'simulations'/p for p in ('profile.json','model.py')]);files.extend(root/'data'/p for p in ['u-layout.json','m-layout.json']);files.extend(root/'data'/(tag+str(i)+'.json') for tag in 'um' for i in range(1,len(json.loads((root/'data'/(tag+'-layout.json')).read_text(encoding='utf8'))['files'])+1))
    files.append(root/'references/qwen4/results/cross-chunk-kv-residency/artifact/ablation.jsonl')
    h={p.relative_to(root).as_posix():digest(p) for p in sorted(set(files))}
    record=dict(mode='full' if '--full' in sys.argv else 'tables-and-fixtures',rows=stats,links=links,tests=tests,sha256=h)
    (root/'checkpoints'/('theory-full.json' if '--full' in sys.argv else 'theory.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('OK',record['mode'],len(h),'files',links,'chapter links',sum(stats.values()),'table rows',len(tests),'checks')
if __name__=='__main__':main()
