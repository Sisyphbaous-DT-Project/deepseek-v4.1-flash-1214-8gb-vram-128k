from headers import *
import math,csv
qnames={0:'F32',1:'F16',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',22:'IQ2_S',29:'IQ1_M',30:'BF16'}
blocks={0:1024,1:512,8:272,10:84,11:110,12:144,13:176,14:210,16:66,17:74,18:98,19:50,20:144,22:82,29:56,30:512}
def audit(tag):
 first=load(tag+'1.json');meta=first['metadata'];sh=[load(tag+str(i+1)+'.json') for i in range(meta['split.count'])];ts=[x for d in sh for x in d['tensors']];assert len(ts)==len(set(x['name'] for x in ts))==meta['split.tensors.count']
 assert all(d['metadata']['split.no']==i and d['metadata']['split.count']==len(sh) for i,d in enumerate(sh))
 sums=collections.Counter();P=collections.Counter();layer=[{} for _ in range(40)];q=collections.Counter()
 for t in ts:
  name=t['name']; typ=t['q']; size=t['span'];n=math.prod(t['shape']);cat='dense'
  if typ in blocks: assert 0<=size-n*blocks[typ]/256<32,(name,size,typ)
  if '_exps.' in name:
   cat='experts';assert t['shape'][-1]==384 and size%384==0
   l=int(name.split('.')[1]);m=name.split('_')[1];layer[l][m]=size//384;layer[l][m+'_q']=qnames.get(typ,typ);q[typ]+=1
  elif name=='per_layer_token_embd.weight':cat='ple'
  elif name=='token_embd.weight':cat='token'
  elif name=='output.weight':cat='output'
  elif 'shexp' in name:cat='shared'
  elif 'gate_inp' in name:cat='router'
  elif 'attn' in name or 'indexer' in name:cat='attention'
  sums[cat]+=size;P[cat]+=n
 for i,r in enumerate(layer):r.update(layer=i,expert=sum(r[m] for m in ['gate','up','down']));r['token']=r['expert']*6
 disk=sum(d['size'] for d in sh);h=dict(files=[dict(url=d['url'],size=d['size'],commit=d['commit']) for d in sh],disk=disk,overhead=disk-sum(sums.values()),bytes=sums,parameters=P,token=sum(r['token'] for r in layer),q=q,layers=layer);assert h['token']*64==sums['experts'];save(tag+'-layout.json',h)
 with (D/(tag+'-layers.csv')).open('w',newline='') as f:w=csv.DictWriter(f,['layer','gate','up','down','gate_q','up_q','down_q','expert','token']);w.writeheader();w.writerows(layer)
 print(tag,disk,h['overhead'],sums,sum(P.values()),h['token'],q,collections.Counter(r['expert'] for r in layer))
if __name__=='__main__':
 for t in sys.argv[1:] or ['u','a','m','q','std','gs']:audit(t)
 if (D/'a1.json').exists():
  u,a=[load(t+'1.json')['hashes'] for t in 'ua'];keys=[k for k in set(u)|set(a) if k.startswith(('deepseek41.','tokenizer.'))];diff={k:u.get(k)==a.get(k) for k in sorted(keys)};save('crosscheck.json',diff);print('different', [k for k in diff if not diff[k]])
