"""Read rank + inverse tables. This format has NO frequencies."""
import json,struct,collections,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
out={}
for f in (p.parent/'references/qwen4/profiles/q4').glob('*.bin'):
 b=f.read_bytes();magic,ver,L,E,n,m=struct.unpack_from('<4s5I',b);assert (magic,ver,L,E,n,m)==(b'STRP',1,40,256,10240,10240) and len(b)==24+8*n
 pairs=list(struct.iter_unpack('<HH',b[24:24+4*n]));rank=struct.unpack_from('<10240i',b,24+4*n);assert all(rank[l*E+e]==r for r,(l,e) in enumerate(pairs))
 cuts={}
 for k in [256,768,1100,2048]:
  counter=collections.Counter(l for l,e in pairs[:k]);a=[counter[i] for i in range(L)];cuts[k]=dict(per_layer=a,mn=min(a),mx=max(a),untouched=a.count(0))
 out[f.name]=dict(sha256=hashlib.sha256(b).hexdigest(),prefix=cuts);print(f.name,cuts[1100])
(p/'strp.json').write_text(json.dumps(out,indent=1))
