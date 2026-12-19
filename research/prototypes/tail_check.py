"""Full depth W128 scalar dependency witness. Not a model-quality benchmark."""
import math,json,hashlib,struct,random
from pathlib import Path
W=128;D=20;B=6;R=W+B
# Both the full and compact paths see the full producer memory and use absolute indices.
def fwd(v,keep,tri=False):
 n=len(v);start=max(0,n-keep);x=v[start:];check=[];rows=0
 for j in range(D):
  assert len(x)>=min(n,R)
  check.append(x[-R:]);y=[]
  output_start=max(0,n-max(1,R+(D-2-j)*(W-1))) if tri and j<D-1 else (n-1 if tri else start)
  assert start<=output_start
  for i in range(output_start,n):
   # Nonzero edge to oldest visible raw row, plus a selected global historical row.
   old=x[max(start,i-W+1)-start];idx=(i*167+31*j)%(i+1)
   y.append(.8125*old+.125*x[i-start]+.0625*v[idx])
  x=y;start=output_start;rows+=len(x)
 return x[-1],check,rows
out=[]
for n in (257,2560,4097,8192,16385,65536,131072):
 g=random.Random(n);v=[g.uniform(-1,1) for _ in range(n)];base=fwd(v,n);need=R+(D-1)*(W-1)
 for mode,keep,tri in [('strict_rect',2560,False),('strict_triangle',need,True),('lose_one',need-1,False),('short',140,False)]:
  z=fwd(v,keep,tri);match=z[:2]==base[:2];expected=mode.startswith('strict') or n<=keep;assert match==expected,(mode,n,match)
  out.append(dict(n=n,mode=mode,keys_and_last_equal=match,last_abs_delta=abs(z[0]-base[0]),max_raw_delta=max(abs(a-b) for u,t in zip(base[1],z[1]) for a,b in zip(u,t)),consumer_output_rows=z[2],full_output_rows=base[2]))
print('checks',len(out),'last',out[-4:]);Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=1))
