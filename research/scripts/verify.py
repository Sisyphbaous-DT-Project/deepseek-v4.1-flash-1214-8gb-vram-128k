"""Recheck the delivered offline artifacts; no inference, remote access, benchmarks or model downloads."""
from pathlib import Path
import csv,json,hashlib,sys,subprocess,re,math,os,shutil
from html.parser import HTMLParser
R=Path(__file__).resolve().parents[1];os.chdir(R)
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def records(p):
 with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
report={};runs=[]
for path,args in [('simulations/check.py',[]),('agents/wave-01/arch/复核.py',[]),('agents/wave-02/mathcheck/recompute.py',[]),('agents/wave-03/qwen-logs/recompute.py',['--check']),('agents/wave-04/yoco/yoco_logic.py',[]),('agents/wave-04/dspark/ssd_union.py',['--check']),('agents/wave-04/joint-check/recheck.py',[])]:
 p=Path(path).resolve();q=subprocess.run([sys.executable,'-X','utf8','-B',p.name,*args],cwd=p.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=35)
 if q.returncode:print(path,q.stdout.decode('utf8','replace')[-1600:]);raise RuntimeError(path)
 runs.append(dict(script=path,args=args,exit=q.returncode,output_sha=hashlib.sha256(q.stdout).hexdigest()));print('OK',path)
report['checks']=runs
for t in ['u','m','a','q','std','gs']:
 d=load('data/'+t+'-layout.json');assert sum(r['size']for r in d['files'])==d['disk']==sum(d['bytes'].values())+d['overhead'];assert sum(r['expert']*6 for r in d['layers'])==d['token']==d['bytes']['experts']//64
 assert len(d['layers'])==40 and all(r['commit'] for r in d['files']);report[t]=[d['token'],d['disk']]
assert sum(r['size']for r in load('data/sha256.json'))==report['u'][1]
rows=load('data/rows.json');assert sum(len(r['matched']) for r in rows)==192 and min(min(r['matched'])for r in rows)>.94
assert len(load('prototypes/stripe.json')['parity'])==48
assert len(load('prototypes/tail_check.json'))==28
assert len(records('simulations/results/trace.csv'))==40
assert len(records('simulations/results/tasks.csv'))==40
assert len(records('simulations/results/capacity.csv'))==72
for x in records('simulations/results/context.csv'):
 assert bool(x['pp_s'])==(x['fit']=='True')
assert len(records('simulations/results/grid.csv'))==1704
v=records('prototypes/portfolio.csv');assert len(v)==6240
for r in v:
 assert int(r['context'])==int(r['N'])+1024 and bool(r['pp_tps'])==(r['fit']=='True')
 if r['fit']=='True':assert float(r['pp_s'])>=max(float(r[k]) for k in ('gpu_s','transfer_s','io_s')) and float(r['pp_VRAM'])<=4.95
report['joint_rows']=len(v);report['joint_passing']=sum(x['fit']=='True' for x in v);assert report['joint_passing']==3488
md=sorted(R.glob('*.md'));links=[]
for p in md:
 body=re.sub(r'```.*?```','',p.read_text(encoding='utf8'),flags=re.S)
 for h in re.findall(r'\]\(([^)\n]+)\)',body):
  if h.startswith(('http','#')):continue
  assert (R/h.split('#')[0]).exists(),(p.name,h);links.append(h)
report['md_links']=len(links)
text=(R/'研究对照.html').read_text(encoding='utf8');assert text.count('<section id=')==11 and text.count('<script>')==1
js=text.split('<script>')[1].split('</script>')[0];assert 'fetch(' not in js and 'http' not in js
if shutil.which('node'):
 stub="""const mock={};const ss=['first','N','B','mode','profile'].map((id,i)=>({id,value:['u','131072','4096','exact','test'][i]}));const document={querySelectorAll:()=>ss,querySelector:k=>mock[k]??={}};"""
 test="""for(const row of data){for(const f of ss)f.value=row[f.id];paint();if(!mock['#cards'].innerHTML.includes(row.fit==='True'?(row.pp_s/60).toFixed(1):'超预算'))throw Error('card mismatch')}console.log(data.length)"""
 j=subprocess.run(['node','-'],input=(stub+'\n'+js+';\n'+test).encode(),stdout=subprocess.PIPE,check=True,timeout=15);report['ui_cases']=int(j.stdout);assert report['ui_cases']==162
files=md+[R/'研究对照.html']+list((R/'simulations').glob('*.py'))+list((R/'scripts').glob('*.*'))+list((R/'prototypes').glob('*.py'))+[R/'simulations/profile.json',R/'prototypes/portfolio.csv',R/'simulations/results/compare.csv']
report['hashes']={p.relative_to(R).as_posix():digest(p) for p in files};(R/'checkpoints/verified.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8');print('OK',len(files),'files',len(links),'links',report.get('ui_cases'),'UI cases')
