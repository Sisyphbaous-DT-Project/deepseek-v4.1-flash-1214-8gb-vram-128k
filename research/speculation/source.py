"""Fetch only the public JSON file index and the pinned publisher's README. No model file endpoints."""
from pathlib import Path
import requests, json, hashlib
D=Path(__file__).resolve().parent
repo='MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE'
rev='c9247319d815e366b5ee1ac0a9a9650350c8e113'
root='https://hf-mirror.com/'
if __name__=='__main__':
    for name,path in [('card.md',repo+'/raw/'+rev+'/README.md'),('tree.json','api/models/'+repo+'/tree/'+rev)]:
        dst=D/name
        if dst.exists():continue
        with requests.get(root+path,timeout=25,allow_redirects=False,stream=True) as r:
            assert r.status_code==200,r.status_code
            raw=r.raw.read(200001,decode_content=True);assert len(raw)<200000
            if name=='card.md':assert b'SmartQ6K' in raw and b'IQ2_XXS' in raw
            else:assert isinstance(json.loads(raw),list)
            dst.write_bytes(raw);print(name,len(raw),hashlib.sha256(raw).hexdigest())
