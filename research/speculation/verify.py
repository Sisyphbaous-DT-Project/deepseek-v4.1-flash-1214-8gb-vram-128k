"""Offline full-table rebuild. Only executes the self-authored numerical models and local page check."""
from adapt import *
import json,hashlib,subprocess,re
from pathlib import Path
root=D.parent

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(f):
    with (D/(f+'.csv')).open(encoding='utf8') as fp:return list(csv.DictReader(fp))

def validate():
    assert __debug__;stats={};runs=[]
    tree=json.loads((D/'tree.json').read_text(encoding='utf8'));entry=next(i for i in tree if i['path'].endswith('.gguf'))
    assert entry['size']==4139505728 and entry['lfs']['oid'] in (D/'card.md').read_text(encoding='utf8')
    assert MRE==3*5120*2304*66//256 and MRE*384==3503554560
    expected={'inventory':1164,'plans':7936,'placements':13230,'best':1050,'limits':120,'pressure':648,'rolling':840,'draft_budget':600,'adaptive':336,'frontier':256}
    paths=[D/(x+'.csv')for x in expected]+[root/'投机解码对照.html'];oldhash={p:digest(p)for p in paths}
    for path,args in [('agents/wave-08/alternatives/check_synthetic.py',[]),('agents/wave-09/stopping/stopping_math.py',[]),('agents/wave-09/verify/check_math.py',[])]+[('speculation/'+x+'.py',[]) for x in ['sweep','rolling','adapt','frontier','view']]:
        p=root/path;r=subprocess.run([sys.executable,'-B','-X','utf8',p.name,*args],cwd=p.parent,capture_output=True,text=True,encoding='utf8')
        if r.returncode:raise RuntimeError(path+'\n'+r.stdout+'\n'+r.stderr)
        print('PASS',path,flush=True);runs.append((path,r.returncode,hashlib.sha256(r.stdout.encode()).hexdigest()))
    assert not [p.name for p in paths if oldhash[p]!=digest(p)]
    for f,count in expected.items():
        rr=records(f);stats[f]=len(rr);assert len(rr)==count
        for z in rr:
            if z.get('fit')=='True':assert float(z['ram'])<=15.00001 and float(z['vram'])<=4.95 and float(z['cache'])>=0
            if 'Y'in z and 'tps'in z:assert abs(float(z['tps'])*float(z['sec'])-float(z['Y']))<1e-8
            if 'pvalid'in z:assert -1e-10<=float(z['pvalid'])<=1.00001
            if 'verify_rows'in z:assert float(z['Y'])<=float(z['verify_rows'])+1e-8
            if 'io_per_tok'in z:assert float(z['tps'])*float(z['io_per_tok'])<=float(z['bw'])+1e-8
    # Exhaustive first rejection vs analytical valid-pin probabilities; check strong AR equality.
    count=0
    for n,a in itertools.product(range(2,7),(.0,.37,.8,.95,1.)):
        cases={r['plan']:r for r in measures(131072,'u','MRE',.25,0,.3,a)}
        for plan in parts(n):
            y=v=0
            for j in range(n):
                w=a**j*((1-a) if j<n-1 else 1);y+=w*(j+1);final=next(x for x in itertools.accumulate(plan) if x>=j+1);v+=w*(final==j+1)
            z=cases['+'.join(map(str,plan))];assert abs(z['Y']-y)+abs(z['pvalid']-v)<1e-8;count+=1
    for r in [0,.08,.30,.5,.7,.85,.95]:
        ar=best('AR',n=131072,tag='u',a=.8,r=r)['tps'];q=winner(kind='AR')['tps'];pin=pinned(131072,'u',r,2.85,'cpu')[0]
        assert abs(ar-max(q,pin))<1e-9
    # Independently check all policy iterations against stationary deterministic alternatives for a restricted 2-action subset at 4 signals.
    mat=matrix('MRE',.25,True,'cpu',2.85,.85);all2=[AR,('MRE',(3,3))];bestvalue=0
    for acts in itertools.product(all2,repeat=8):
        st=[]
        for p in (0,1):st.append([sum(mat[p,s,acts[4*p+s]][i]for s in range(4))for i in range(3)])
        w0=1-st[1][2];w1=st[0][2];bestvalue=max(bestvalue,(w0*st[0][0]+w1*st[1][0])/(w0*st[0][1]+w1*st[1][1]))
    unconstrained=opt('MRE',.25,True,.85,('AR','lookup','MRE'))
    assert unconstrained['rate']+1e-8>=bestvalue and abs(unconstrained['rate']-2.690070185)<1e-8
    docs=[next(root.glob(str(x)+'-*.md')) for x in (31,32,33)];links=0
    for p in docs:
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if ref.startswith(('http:','https:','#')):continue
            assert (root/ref.split('#')[0]).is_file(),ref;links+=1
    files=docs+[root/'投机解码对照.html']+[p for p in D.glob('*')if p.is_file()]+[p for p in (root/'agents').glob('wave-0[89]/*/*') if p.is_file()]
    assert len([p for p in files if p.name=='report.md'])==6
    h={p.relative_to(root).as_posix():digest(p)for p in files}
    log=dict(rows=stats,rebuild=runs,checks=dict(cuts=count,ar=7,restricted_policies=256,links=links),sha256=h)
    (root/'checkpoints'/'speculation-verified.json').write_text(json.dumps(log,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('OK',len(h),'files',links,'links',sum(stats.values()),'rows',count,'first-rejection checks 256 restricted policies')
if __name__=='__main__':validate()
