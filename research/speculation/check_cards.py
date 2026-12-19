"""Only JSON repository metadata and plain text README for candidate disambiguation."""
from catalog_index import *
repos=['SubconsciousDev/deepseek-v4.1-flash-1017-dspark','ElXreno/DS-V4.1-Flash-1017-DFly2-B6','ElXreno/DS-V4.1-Flash-1017-DFly2-B6-GGUF','Polydim-Einsof/deepseek-v4.1-flash-pmtp','Chungulus/DeepSeek-V4.1-Flash-1214-Uncensored-MTP-GGUF','shinmegamiboson/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-dspark','Lucebox/DeepSeek-V4.1-Flash-DSpark-GGUF','AngelSlim/DS-V4.1-Flash-DFly2-B6','peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF','MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE','unsloth/DeepSeek-V4.1-Flash-1214-GGUF']
def fetch(repo):
    ans={'repo':repo}
    try:
        d=requests.get(root+'/'+repo,timeout=14,allow_redirects=False).json();rev=d['sha'];assert re.fullmatch('[a-f0-9]{40}',rev)
        files=[s['rfilename'] for s in d.get('siblings',[])];ans.update(sha=rev,files_count=len(files),draft_files=[s for s in files if len(files)<20 or re.search(r'dspark|draft|mtp|dfly',s,re.I)],base=(d.get('cardData') or {}).get('base_model'),gguf={k:v for k,v in (d.get('gguf') or {}).items() if k in ('architecture','total')})
        if repo.startswith(('MicaQuant/','unsloth/')):return ans
        r=requests.get('https://hf-mirror.com/'+repo+'/raw/'+rev+'/README.md',timeout=16,allow_redirects=False,stream=True);r.raise_for_status();assert r.status_code==200
        text=r.raw.read(100000,decode_content=True).decode('utf8');ans['snippets']=[z[:480] for z in text.splitlines() if re.search(r'aspec|1017|1214|dfly|draft|MTP|DSpark|training|trained|adversarial',z,re.I)][:14]
    except Exception as e:ans['error']=type(e).__name__
    return ans
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:rows=list(ex.map(fetch,repos))
    (D/'more_cards.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    for r in rows:print(r['repo'],r.get('files_count'),r.get('base'),r.get('error'),r.get('draft_files',[])[:4],r.get('snippets',[])[:3])
