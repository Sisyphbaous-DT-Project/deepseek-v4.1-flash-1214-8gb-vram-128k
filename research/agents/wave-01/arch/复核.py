import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent / '证据'

def load(name):
    return json.loads((ROOT / name).read_bytes())

def sha(b):
    return hashlib.sha256(b).hexdigest()

def blob(b):
    return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def pad(n, m):
    return (n + m - 1)//m*m

def dsml(version):
    src = ROOT/f'HF-{version}'/'encoding'/'encoding.py'
    spec = importlib.util.spec_from_file_location(f'encoding_{version}', src)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    calls = ('<｜DSML｜ calls>\n'
             '<｜DSML｜ invoke name="fruit">\n'
             '<｜DSML｜ parameter name="kind" string="true">pear</｜DSML｜ parameter>\n'
             '</｜DSML｜ invoke>\n'
             '<｜DSML｜ invoke name="basket">\n'
             '<｜DSML｜ parameter name="count" string="false">2</｜DSML｜ parameter>\n'
             '</｜DSML｜ invoke>\n'
             '</｜DSML｜ calls>')
    result = m.parse_message_from_completion_text('\n\n'+calls+m.eos_token, 'chat')['tool_calls']
    assert len(result) == 2 and result[0]['function']['name'] == 'fruit' and result[1]['function']['name'] == 'basket'
    assert json.loads(result[0]['function']['arguments']) == {'kind':'pear'}
    assert json.loads(result[1]['function']['arguments']) == {'count':2}

H = load('HF-来源清单.json')
I = load('InferSSD-来源清单.json')
W = load('HF-权重树元数据.json')
nh = 0
for v, r in H.items():
    for e in r['条目']:
        if 'sha256' not in e:
            continue
        b = (ROOT/f'HF-{v}'/e['path']).read_bytes()
        assert len(b) == e['size'] and blob(b) == e['oid'] and sha(b) == e['sha256']
        nh += 1
for e in I:
    b = (ROOT/e['本地文件']).read_bytes()
    assert sha(b) == e['本地SHA256']
    if e['Git Blob']:
        assert blob(b) == e['Git Blob']
assert set(W['1214']) == set(W['1017']) and len(W['1214']) == 48
assert all(W['1214'][p]['lfs']['oid'] != W['1017'][p]['lfs']['oid'] for p in W['1214'])
assert [sum(x['size'] for x in W[v].values()) for v in ('1214','1017')] == [510296712944,510296708312]

for v in ('1214','1017'):
    dsml(v)
print('HF files:',nh,'InferSSD files/excerpts:',len(I),'different LFS hashes: 48/48; DSML: 2/2')

cfg = load('HF-1214/config.json')['text_config']
u, d, idx = 512, cfg['head_dim'], cfg['index_head_dim']
l, sources, w = cfg['num_hidden_layers'], cfg['kv_source_layer_ids'], cfg['sliding_window']
ratios = [cfg['compress_ratios'][i] for i in sources]
rmin, r_first = min(ratios), ratios[0]
state = 8*(d*sum(ratios)+idx*r_first*len(sources))
assert (ratios,state)==([2,2,2,1],36*1024)
for c in (512,4096,16384,65536,131072,1048576):
    raw = l*pad(min(c,w+u),256)*d*2
    rows = pad(max(1,(c+rmin-1)//rmin),256)
    kv, key = len(sources)*rows*d*2, len(sources)*rows*idx*2
    reference = sum(c//r for r in ratios)*(d+idx)*2
    print(c, 'raw',raw,'kv',kv,'index',key,'state',state,'total',raw+kv+key+state,'HF history',reference)
    if c==1048576:
        assert (raw,kv,key,state,reference)==(30<<20,4<<30,1<<30,36<<10,3355443200)
