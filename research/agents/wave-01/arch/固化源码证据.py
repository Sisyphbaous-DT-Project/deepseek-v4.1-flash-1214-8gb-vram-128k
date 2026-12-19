import hashlib, json, re, sys
from pathlib import Path

REV = 'ad6ceedb7980bf7e413bdcde2671e575d7098f73'
ROOT = Path(__file__).resolve().parent / '证据'
DEST = ROOT / 'InferSSD'
FILES = {
    'engine/src/llama-kv-cache-dsv4.cpp':('f3c70d546b234520248eca875cae5028771e357f', None),
    'engine/src/models/deepseek41.cpp':('32669d640b1da07ef270831cc97b71114ddf0aa9', None),
    'engine/src/llama-model.cpp':(None, [(2399,2510),(4315,4352),(8228,8348),(12465,12500),(13880,13904),(15350,15370)]),
    'engine/src/llama-kv-cache.cpp':(None, [(380,557),(3981,4009),(4270,4290)]),
    'engine/src/llama-context.cpp':(None, [(65,79),(145,162),(270,280),(328,350),(588,673),(8382,8420),(8458,8500)]),
    'engine/src/llama-graph.cpp':(None, [(809,839),(944,994),(4095,4132)]),
}

def extract(path):
    b = Path(path).read_bytes()
    b = b.replace(b'\r\n', b'\n')
    return b.split(b'\n```\n',1)[1].rsplit(b'\n```',1)[0]

def oid(b):
    return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def digest(b):
    return hashlib.sha256(b).hexdigest()

if __name__ == '__main__':
    assert len(sys.argv)-1 == len(FILES)
    records = []
    for (name,(expected,ranges)), path in zip(FILES.items(),sys.argv[1:]):
        b = extract(path)
        if expected:
            b = next(c for c in (b,b+b'\n',b.rstrip(b'\n')+b'\n') if oid(c)==expected)
        lines = b.decode().splitlines()
        print(name,len(b),len(lines),oid(b))
        dst = DEST / Path(name).name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if ranges:
            dst = dst.with_suffix(dst.suffix + '.摘录.txt')
            b = ('\n'.join(f'{i+1}\t{lines[i]}' for s,e in ranges for i in range(s-1,min(e,len(lines))))+'\n').encode()
        dst.write_bytes(b)
        records.append({'路径':name,'提交':REV,'Git Blob':expected,'官方固定URL':f'https://github.com/wici-ai/inferssd/blob/{REV}/{name}','类型':'固定提交的带原行号摘录' if ranges else '与固定提交 Git blob 一致的原始文件','本地文件':str(dst.relative_to(ROOT)), '本地SHA256':digest(b), '原文件行数':len(lines)})
    (ROOT/'InferSSD-来源清单.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
