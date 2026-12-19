from headers import *
import math
r=next(x for x in load('../agents/wave-04/refresh/detail-pass.json')['details'] if x['id'].startswith('Baekpica/'))
parts=sorted((x for x in r['files'] if '.gguf.part' in x['path']),key=lambda x:x['path']);assert len(parts)==40
name='hvq-assembled-header.json';n=sum(x['bytes'] for x in parts)
if not (D/name).exists():
 url='https://hf-mirror.com/'+r['id']+'/resolve/'+r['sha']+'/'+parts[0]['path'];cap=8*2**20
 with requests.get(url,headers={'Range':f'bytes=0-{cap-1}'},stream=True,timeout=35) as res:
  assert res.status_code==206 and res.headers['Content-Range']==f"bytes 0-{cap-1}/{parts[0]['bytes']}",res.status_code
  b=res.raw.read(cap);print('magic',b[:4]);g=GG(b,n).head;g.update(url=url,assembled=n,parts=40,read=len(b));save(name,g)
x=load(name);print(n,len(x['tensors']),x['base'],x['metadata'].get('general.architecture'));print(collections.Counter((re.sub(r'blk.\d+','blk.l',t['name']),t['q'],str(t['shape']),t['span'])for t in x['tensors']if 'exps' in t['name']).most_common(12));print(collections.Counter(t['q']for t in x['tensors']));print(sorted(x['tensors'],key=lambda t:t['span'],reverse=True)[:3])
