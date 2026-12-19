"""Independent discrete checks for the final model. No system access beyond local text and JSON/CSV."""
from search import plan,slab,prune,transit,ACTIONS,suffix
from decode import *
import random,json
from math import isclose

def same(a,b):assert abs(a-b)<1e-6,(a,b)

def run():
    rng=random.Random(1214);res={}
    # Independent 3-resource event schedule, indices not ring-buffered.
    for _ in range(1024):
        H,V=[rng.randrange(1,5) for j in range(2)];n=rng.randrange(1,32)
        ds,ps,gs=[[rng.randrange(1,25) for _ in range(n)] for _ in range(3)]
        disk=[];pci=[];gpu=[]
        for i in range(n):
            disk.append(max(disk[-1] if i else 0,pci[i-H] if i>=H else 0)+ds[i])
            pci.append(max(disk[i],pci[-1] if i else 0,gpu[i-V] if i>=V else 0)+ps[i])
            gpu.append(max(pci[i],gpu[-1] if i else 0)+gs[i])
        t,g=pipeline(ds,ps,gs,H,V);same(t,gpu[-1]);same(sum(g),t-sum(ds))
    res['pipeline']=1024
    # Enumerate every legitimate two-stage job sequence (Catalan paths) for each miss count.
    def brute(m,ra,rb,ca,cb):
        def visit(j,k,d,t):
            if k==m:return t
            choices=[]
            if j<m:choices.append(visit(j+1,k,d+ra,max(t,d+ra)+ca))
            if k<j:choices.append(visit(j,k+1,d+rb,max(t,d+rb)+cb))
            return min(choices)
        return visit(0,0,0,(6-m)*(ca+cb))
    for _ in range(300):
        m=rng.randrange(7);a,b,c,d=[rng.randrange(1,9) for j in range(4)]
        same(brute(m,a,b,c,d),optimize(m,(a,b),(c,d))[0])
    res['split_brute']=300;proven=0
    for tag,bw in itertools.product('um',(2.15,2.85,3.1)):
        a=model(tag)
        for layer in a.h['layers']:
            cpu=[5120*2304/GB/.79/a.c.cpu_dot.get(layer[k+'_q'],a.c.cpu_dot['other']) for k in ('gate','up','down')]
            assert layer['expert']*1.002/GB/bw >=sum(cpu)+sum(cpu[:2]) and layer['down']*1.002/GB/bw>=sum(cpu[:2]);proven+=1
        for x,y in zip(cost(tag,131072,bw,.79,0,'last'),cost(tag,131072,bw,.79,0,'split')):same(x,y)
    res['layer_conditions']=proven
    # Independent simulation of finite, next-slab-only credit, versus every composition, including non-power-of-two multiples.
    def replay(zs,C):
        t=x=0.
        for j,z in enumerate(zs):
            t+=z['c']+.01;prev=0
            for point in (z['i1'],z['i2']):
                x+=point-prev;prev=point;t+=max(0,z['q']-x);x=max(0,x-z['q'])
            x=min(x+z['I']-prev,C,2*zs[j+1]['q'] if j+1<len(zs) else 0)
        return t
    compos=0
    for N,credit in itertools.product((2048,6144,10240,12288,14336,16384),(0,4096,16384)):
        paths=[];C=2*ple_cost(credit,'mid')
        def paths_from(p,zs):
            if p==N:paths.append(replay(zs,C));return
            for b,g in ACTIONS:
                if p+g>N:continue
                z=slab(N,'u',p,b,g,'mid',False,512,8,False)
                if z['fit'] and z['ppRAM']+(credit-g)*48*144/Gi<=15:paths_from(p+g,zs+[z])
        paths_from(0,[]);compos+=len(paths)
        same(min(paths)+suffix(N,'u','mid',False,512,8,False)[0],plan(N,credit=credit)['ss'])
    res['variable_brute_paths']=compos
    for g in (2048,4096,8192,16384,32768):
        n=131072;b=min(g,4096);d=case(n,B=b,G=g);s=[slab(n,'u',p,b,g,'mid',False,512,8,False) for p in range(0,n,g)]
        same(d['raw_s'],replay(s,2*ple_cost(g,'mid'))-len(s)*.01+suffix(n,'u','mid',False,512,8,False)[0])
        assert d['rows']==20*n+24264 and d['pp_s']>=d['floor_s']
        q=quantum('mid');same(d['ple_wait']/q,round(d['ple_wait']/q))
    res['fixed_consistency']=5
    for b in [2048,4096,8192,1]+[134+i*127 for i in range(19)]:
        for order in ('flat','hotfirst','coldfirst','balance'):
            x=counts(b,384 if b in (2048,4096,8192) else unique(b),order,8);tokens=[set() for _ in range(b)];j=0
            for i,cnt in enumerate(x):
                for _ in range(cnt):tokens[j%b].add(i);j+=1
            assert all(len(t)==6 for t in tokens)
    res['top6_routes']=92
    for name in ('grid','ablation','variable','stress','decode'):
        with (D/(name+'.csv')).open(encoding='utf8') as f:rows=list(csv.DictReader(f))
        for r in rows:
            if name in ('grid','ablation'):
                assert (r['fit']=='True')==bool(r['task']) and float(r['floor_s'])<=float(r['raw_s'])+1e-7
                assert (r['ppfit']=='True')==bool(r['pp_s'])
                if r['fit']=='True':assert max(float(r[k]) for k in ('ppRAM','switchRAM','dRAM'))<=15.00001 and max(float(r[k]) for k in ('ppVRAM','dVRAM'))<=4.95
            elif name=='decode':assert 0<float(r['slow'])<=float(r['iid'])+1e-7<=float(r['fast'])+2e-7
            else:assert float(r['ss'])<=float(r['fix'])+1e-6
        res[name]=len(rows)
    print(res);(D/'checks.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf8',newline='\r\n')
if __name__=='__main__':run()
