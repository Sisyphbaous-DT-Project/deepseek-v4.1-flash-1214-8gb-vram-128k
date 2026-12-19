from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent / '证据'
HF = 'https://hf-mirror.com'
REVS = {'1214': '1589ebaad349c28fa53ee02584ff0b48c1728522', '1017': '08c8657f02291e11b6f6b63e0e16014f8e748518'}
FILES = ['README.md', 'config.json', 'tokenizer_config.json', 'chat_template.jinja', 'encoding/README.md', 'encoding/encoding.py', 'encoding/test_encoding.py', 'encoding/tests/test_output_2.txt', 'inference/README.md', 'inference/config.json', 'inference/model.py', 'inference/engram.py', 'inference/kernel.py', 'inference/generate.py', 'inference/run.sh']
META = {'tokenizer.json', 'model.safetensors.index.json'}
LIMIT = 180_000

def fetch(url, cap=LIMIT):
    with urlopen(Request(url, headers={'User-Agent':'Mozilla/5.0'}), timeout=18) as r:
        b = r.read(cap + 1)
    assert len(b) <= cap, (url, len(b))
    return b

def write(path, b):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)

def version(arg):
    tag, rev = arg
    repo = f'deepseek-ai/DeepSeek-V4.1-Flash-{tag}'
    tree_url = f'{HF}/api/models/{repo}/tree/{rev}?recursive=true'
    tree = {e['path']: e for e in json.loads(fetch(tree_url, 120_000)) if e['type'] == 'file'}
    def one(name):
        e = tree[name]
        rec = {k:e[k] for k in ('path', 'size', 'oid')}
        rec['官方固定URL'] = f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
        if name in FILES:
            url = f'{HF}/{repo}/resolve/{rev}/{name}'
            b = fetch(url, e['size'])
            oid = sha1(f'blob {len(b)}\0'.encode() + b).hexdigest()
            assert len(b) == e['size'] and oid == e['oid'], (name, oid, e['oid'])
            write(ROOT / f'HF-{tag}' / name, b)
            rec.update({'取证URL':url, 'sha256':sha256(b).hexdigest(), '行数':len(b.splitlines())})
        return rec
    with ThreadPoolExecutor(max_workers=6) as pool:
        return {'仓库':repo,'提交':rev,'树查询URL':tree_url,'条目':list(pool.map(one, FILES+sorted(META)))}

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = dict(zip(REVS, pool.map(version, REVS.items())))
    write(ROOT / 'HF-来源清单.json', (json.dumps(result, ensure_ascii=False, indent=2)+'\n').encode())
    for a,b in zip(result['1214']['条目'],result['1017']['条目']):
        print(a['path'], a['size'], b['size'], 'same' if a['oid']==b['oid'] else 'diff')
