from catalog_index import *
meta=json.loads((D/'more_cards.json').read_text(encoding='utf8'))
reqs=[(idx,p) for idx in (0,2,5,8,10) for p in (['tree/','tree/Maya-XS','tree/dspark','README.md'] if idx==8 else ['tree/','dspark_export.json','README.md'] if idx==0 else ['tree/','manifest.json'] if idx==5 else ['tree/'])]
def getone(q):
    idx,p=q;r=meta[idx];name,sha=r['repo'],r['sha'];path=p.split('/',1)[-1];ans=dict(name=name,sha=sha,path=p)
    try:
        u=(root+'/'+name+'/tree/'+sha+('/'+path if path else '')) if p.startswith('tree/') else 'https://hf-mirror.com/'+name+'/raw/'+sha+'/'+p
        rsp=requests.get(u,timeout=18,stream=True,allow_redirects=False);assert rsp.status_code==200,rsp.status_code
        data=rsp.raw.read(350000,decode_content=True).decode('utf8')
        if p.startswith('tree/'):ans['files']=[(x['path'],x['size'],x.get('lfs',{}).get('oid')) for x in json.loads(data) if idx!=10 or 'dspark' in x['path'].lower()]
        else:ans['text']=data[:4500]
    except Exception as ex:ans['error']=type(ex).__name__
    return ans
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(getone,reqs))
    (D/'extra_index.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    for r in rows:print(r['name'],r['path'],r.get('error'),str([(s,n) for s,n,h in r.get('files',[])])[:600],r.get('text','')[:850])
