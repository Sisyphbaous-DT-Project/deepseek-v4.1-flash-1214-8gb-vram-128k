from headers import *
import math,statistics
# ggml-quants.c dequantize_row_iq4_nl and dequantize_row_q2_K
lut=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
def iq(b):return [struct.unpack_from('<e',b,k)[0]*lut[(b[k+2+j]>>s)&15] for k in range(0,144,18) for s in (0,4) for j in range(16)]
def q2(b):
 d,m=struct.unpack_from('<ee',b,80);return [d*(b[i//16]&15)*((b[16+i//128*32+i%32]>>(2*(i//32%4)))&3)-m*(b[i//16]>>4) for i in range(256)]
def get(key,start,w):
 h=load(key+'.json');p=h['base']+w*start;last=p+w*16-1;f=D/(key+'-'+str(start)+'.bin')
 if not f.exists():
  with requests.get(h['url'],headers={'Range':f'bytes={p}-{last}'},stream=True,timeout=18) as r:
   assert r.status_code==206 and r.headers['Content-Range']==f"bytes {p}-{last}/{h['size']}";b=r.raw.read(w*16);assert len(b)==w*16;f.write_bytes(b)
 b=f.read_bytes();return [(iq if key=='u5' else q2)(b[j:j+w]) for j in range(0,len(b),w)]
def cos(a,b):return sum(x*y for x,y in zip(a,b))/(math.hypot(*a)*math.hypot(*b)+1e-30)
def test(i):
 try:
  a=get('u5',i,144);b=get('a3',i,84);return dict(start=i,matched=[cos(x,y) for x,y in zip(a,b)],shifted=[cos(x,y) for x,y in zip(a,b[1:]+b[:1])],relative_L2=[math.dist(x,y)/(math.hypot(*x)+1e-30) for x,y in zip(a,b)])
 except Exception as e:print(type(e).__name__,i);return dict(start=i,error=type(e).__name__)
if __name__=='__main__':
 offsets=load('u1.json')['metadata']['deepseek41.ple.head_offsets']; starts=[offsets[j]+12345 for j in [0,7,8,15,16,23,24,31,32,39,40,47]]
 with concurrent.futures.ThreadPoolExecutor(3) as pool:out=list(pool.map(test,starts))
 save('rows.json',out)
 for k in ['matched','shifted','relative_L2']:
  v=sum([x.get(k,[]) for x in out],[]);print(k,len(v),statistics.median(v) if v else None,min(v,default=0),max(v,default=0))
