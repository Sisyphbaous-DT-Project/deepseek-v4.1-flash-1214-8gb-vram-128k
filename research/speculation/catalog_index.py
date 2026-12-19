"""Optional metadata-only search. List model ids, never read any model file."""
from pathlib import Path
import requests,json,concurrent.futures,urllib.parse,re
D=Path(__file__).resolve().parent
root='https://hf-mirror.com/api/models';base='deepseek-ai/DeepSeek-V4.1-Flash-1214'
queries=[{'search':q} for q in ['DeepSeek-V4.1-Flash-1214','V4.1-Flash-D','DeepSeek-V4.1-D','1214-DSpark','1214-DFlash','1214-MTP','1214-EAGLE','1214-DFly']]+[{'filter':'base_model:'+x+base}for x in ('','quantized:')]
def get(q):
    u=root;a=[];log=[]
    for i in range(4):
        try:
            r=requests.get(u,params=(q|{'limit':300} if not i else None),timeout=12,allow_redirects=False)
            if not r.ok:log.append(str(r.status_code));break
            body=r.json();assert isinstance(body,list);a.extend(x['id'] for x in body);log.append(len(body))
            u=r.links.get('next',{}).get('url');
            if not u:break
            path=urllib.parse.urlsplit(u);assert path.path=='/api/models' and path.hostname in ('huggingface.co','hf-mirror.com');u=root+'?'+path.query
        except Exception as e:log.append(type(e).__name__);break
    return dict(query=q,counts=log,more=bool(u),ids=sorted(set(a)))
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(get,queries))
    ids=sorted({i for r in rows for i in r['ids']});print([r['counts'] for r in rows],len(ids));print([i for i in ids if re.search(r'dflash|dfly|eagle|dspark|drafter|specul|mtp|medusa|hydra',i,re.I)])
    (D/'catalog_index.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
