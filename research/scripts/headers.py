"""Read bounded GGUF prefixes only. stdlib + requests. Run from any directory."""
import requests,struct,json,hashlib,re,collections,concurrent.futures,sys
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'
def save(f,d): (D/f).write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8')
def load(f):return json.loads((D/f).read_text(encoding='utf8'))
class GG:
 def __init__(self,b,n):
  self.b=b;self.p=0
  assert b[:4]==b'GGUF';self.p=4
  assert self.get('I')==3
  nt,nk=self.get('Q'),self.get('Q'); m={};sig={}
  for _ in range(nk):
   k=self.s(); start=self.p;v=self.val(self.get('I'));sig[k]=hashlib.sha256(b[start:self.p]).hexdigest();m[k]=v if self.p-start<4096 else ('large value '+str(self.p-start))
  t=[]
  for _ in range(nt):
   name=self.s(); dims=[self.get('Q') for j in range(self.get('I'))];q=self.get('I');off=self.get('Q');t.append(dict(name=name,shape=dims,q=q,offset=off))
  a=m.get('general.alignment',32);base=(self.p+a-1)//a*a;t.sort(key=lambda z:z['offset'])
  for j,x in enumerate(t):
   x['span']=(t[j+1]['offset'] if j+1<nt else n-base)-x['offset'];x['absolute']=base+x['offset'];assert x['span']>0
  self.head=dict(size=n,base=base,metadata=m,hashes=sig,tensors=t,header_sha256=hashlib.sha256(b[:self.p]).hexdigest())
 def get(self,f):
  v=struct.unpack_from('<'+f,self.b,self.p)[0];self.p+=struct.calcsize('<'+f);return v
 def s(self):
  n=self.get('Q');self.p+=n
  if self.p>len(self.b):raise struct.error('short')
  return self.b[self.p-n:self.p].decode('utf8',errors='replace')
 def val(self,i):
  if i==8:return self.s()
  if i==9:
   kind=self.get('I');n=self.get('Q');return [self.val(kind) for j in range(n)]
  return self.get('BbHhIif?xxQqd'[i])
def one(item):
 tag,repo,sha,name=item
 if (D/(tag+'.json')).exists():return load(tag+'.json')
 for rev in [sha,'main']:
  url=f'https://hf-mirror.com/{repo}/resolve/{rev}/{name}'
  for cap in ([6291456,12582912] if '00001-of' in name else [131072,524288]):
   try:
    with requests.get(url,headers={'Range':f'bytes=0-{cap-1}','Accept-Encoding':'identity'},stream=True,timeout=(10,35)) as r:
     cr=r.headers.get('Content-Range',''); assert r.status_code==206 and cr.startswith('bytes 0-'),(r.status_code,cr)
     buf=r.raw.read(cap);n=int(cr.split('/')[-1]);h=GG(buf,n).head
     h.update(url=url,repo_sha=sha,received=len(buf),commit=next((x.headers.get('x-repo-commit') for x in [*r.history,r] if x.headers.get('x-repo-commit')),None));save(tag+'.json',h); print(tag,n,h['base'],len(h['tensors']),flush=True);return h
   except struct.error:continue
   except Exception as e:print(tag,type(e).__name__,str(e).split('?')[0][:120],flush=True);break
 raise ValueError(tag)
def run(spec):
 jobs=[]
 for file,key,prefix in spec:
  d=load(file+'.json'); names=[x['rfilename'] for x in d['siblings'] if x['rfilename'].startswith(key+'/') and x['rfilename'].endswith('.gguf')];assert names
  for i,name in enumerate(sorted(names)):jobs.append((prefix+str(i+1),d['id'],d['sha'],name))
 with concurrent.futures.ThreadPoolExecutor(3) as pool: list(pool.map(one,jobs))
if __name__=='__main__':run([('unsloth','UD-IQ1_S','u'),('atomic','IQ2_XS-Engram-Q2_K','a'),('unsloth','UD-IQ1_M','m'),('unsloth','UD-IQ2_XXS','q'),('atomic_std','IQ2_XXS','std'),('atomic','IQ2_XXS-Engram-Q3_K','gs')])
