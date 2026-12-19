import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TABLE_SOURCE = ROOT/'agents/wave-01/deploy/source/engine/ggml/src/ggml-common.h'
REV = 'd84dcdef7b153330554f89c54070152486b12b8f'
BASE = 'https://hf-mirror.com/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/' + REV
FORMATS = {'u': ('UD-IQ1_S', 19, 50), 'm': ('UD-IQ1_M', 16, 66)}
PICKS = [(5, 7, 128), (9, 113, 997), (13, 239, 2480), (19, 367, 4032)]
LIMIT = 5_000_000
ROWS = 32
SEED = 0x12140519


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plan():
    names = {f'blk.{layer}.ffn_down_exps.weight' for layer, _, _ in PICKS}
    tensors = {}
    for ver, (tag, qid, block_bytes) in FORMATS.items():
        for shard in range(1, 6):
            meta_name = f'{ver}{shard}.json'
            blob = (ROOT/'data'/meta_name).read_bytes()
            data = json.loads(blob)
            known_url = f'{BASE}/{tag}/DeepSeek-V4.1-Flash-1214-{tag}-{shard:05d}-of-00005.gguf'
            if (data['url'], data['repo_sha'], data['commit'], data['metadata']['split.no'],
                data['metadata']['split.count']) != (known_url, REV, REV, shard-1, 5):
                raise ValueError(f'unexpected shard provenance: {meta_name}')
            for t in data['tensors']:
                name = t['name']
                if name not in names:
                    continue
                if (ver, name) in tensors or t['q'] != qid or t['shape'] != [2304, 5120, 384]:
                    raise ValueError(f'unexpected geometry or duplicate: {meta_name} {name}')
                width, rows, experts = t['shape']
                physical_row = width//256 * block_bytes
                tensor_bytes = physical_row * rows * experts
                if (t['absolute'] != data['base'] + t['offset'] or t['offset'] < 0 or
                    tensor_bytes > t['span'] or t['absolute'] + t['span'] > data['size']):
                    raise ValueError(f'invalid tensor span: {meta_name} {name}')
                tensors[ver, name] = {
                    'version': ver, 'shard': meta_name, 'shard_metadata_sha256': sha(blob),
                    'url': known_url, 'commit': REV, 'size': data['size'], 'tensor': name,
                    'shape': t['shape'], 'q': qid, 'absolute': t['absolute'], 'span': t['span'],
                    'row_bytes': physical_row,
                }
    result = []
    for layer, expert, row0 in PICKS:
        name = f'blk.{layer}.ffn_down_exps.weight'
        group = []
        for ver, role, e, count in [('u', 'u', expert, ROWS), ('m', 'm', expert, ROWS+1),
                                    ('m', 'm_wrong_expert', expert+1, ROWS)]:
            d = dict(tensors[ver, name])
            _, out_rows, experts = d['shape']
            if not 0 <= e < experts or not 0 <= row0 < row0+count <= out_rows:
                raise ValueError('sample crosses an expert boundary')
            start = d['absolute'] + (e*out_rows + row0)*d['row_bytes']
            size = count*d['row_bytes']
            d.update(layer=layer, expert=e, row0=row0, rows=count, start=start, end=start+size-1,
                     bytes=size, role=role, file=f'L{layer:02d}-E{e:03d}-R{row0:04d}-{role}.bin')
            group.append(d)
        result.append(group)
    if sum(d['bytes'] for g in result for d in g) >= LIMIT:
        raise ValueError('planned reads exceed limit')
    return result


class NoRedirectSession(requests.Session):
    def get_redirect_target(self, resp):
        return None


class RangeRejected(ValueError):
    def __init__(self, message, consumed=0):
        super().__init__(message)
        self.consumed = consumed


def read_range(response, spec):
    if response.status_code != 206:
        raise RangeRejected(f'wanted HTTP 206, saw {response.status_code}')
    header = f"bytes {spec['start']}-{spec['end']}/{spec['size']}"
    if response.headers.get('Content-Range') != header:
        raise RangeRejected('unexpected Content-Range')
    if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
        raise RangeRejected('non-identity Content-Encoding')
    size = spec['bytes']
    if response.headers.get('Content-Length', str(size)) != str(size):
        raise RangeRejected('unexpected Content-Length')
    if response.headers.get('x-repo-commit', REV) != REV:
        raise RangeRejected('unexpected x-repo-commit')
    try:
        raw = response.raw.read(size)
    except Exception as exc:
        raise RangeRejected(f'body read failed: {type(exc).__name__}') from exc
    if len(raw) != size:
        raise RangeRejected('body length does not match Range', len(raw))
    return raw


def cdn_host(url):
    try:
        p = urlsplit(url)
        h = p.hostname or ''
        official = h == 'cas-bridge.xethub.hf.co' or re.fullmatch(r'cdn-lfs(?:-[a-z]{2}-\d+)?\.(?:hf\.co|huggingface\.co)', h)
        if p.scheme == 'https' and official and p.port in (None, 443) and p.username is None and p.password is None and not p.fragment:
            return h
    except ValueError:
        pass
    raise RangeRejected('redirect target is not an allowed official HTTPS weight host')


def request_range(session, spec, rec):
    rec['hops'] = []
    url, host = spec['url'], 'hf-mirror.com'
    headers = {'Range': rec['range'], 'Accept-Encoding': 'identity'}
    for _ in range(5):
        with session.get(url, headers=headers, stream=True, allow_redirects=False, timeout=(8, 18)) as resp:
            status = resp.status_code
            rec.update(status=status, final_host=host)
            rec['hops'].append({'host': host, 'status': status})
            rec['headers'] = {}
            for key, pattern in [('Content-Range', r'bytes \d+-\d+/\d+'), ('Content-Length', r'\d+'),
                                 ('Content-Encoding', r'(?:identity|gzip|br|deflate|zstd)'), ('x-repo-commit', r'[0-9a-f]{40}')]:
                value = resp.headers.get(key)
                if value is not None:
                    rec['headers'][key] = value if re.fullmatch(pattern, value) else '<invalid>'
            if urlsplit(resp.url).hostname != host or resp.history or resp.request.headers.get('Range') != rec['range']:
                raise RangeRejected('request provenance or Range changed')
            if resp.headers.get('x-repo-commit', REV) != REV:
                raise RangeRejected('unexpected x-repo-commit')
            if status not in (301, 302, 303, 307, 308):
                return read_range(resp, spec)
            loc = resp.headers.get('Location')
            if not loc:
                raise RangeRejected('redirect lacks Location')
            try:
                next_url = urljoin(url, loc)
            except ValueError:
                raise RangeRejected('invalid redirect URL') from None
            host = cdn_host(next_url)
            url = next_url
    raise RangeRejected('too many redirects')


def json_out(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def fetch(groups, dst, resume=None):
    log, terminal = [], {}
    reserved = 0
    cached, prior = {}, 0
    if resume:
        source, audit = resume
        prior = audit.get('campaign_reserved_read_bytes', audit['reserved_read_bytes'])
        cached = {r['file']: r for r in audit['requests'] if r['state'] == 'ok'}
    allowlist = {d['url'] for g in groups for d in g}
    with NoRedirectSession() as session:
        session.auth = lambda request: request
        for spec in [d for g in groups for d in g]:
            url = spec['url']
            rec = {'file': spec['file'], 'url': url, 'range': f"bytes={spec['start']}-{spec['end']}",
                   'reserved_bytes': 0, 'consumed_bytes': 0}
            log.append(rec)
            if spec['file'] in cached:
                accepted = cached[spec['file']]
                buf = (source/spec['file']).read_bytes()
                if (accepted['url'], accepted['range'], accepted['status'], accepted['sha256'], len(buf)) != (
                    url, rec['range'], 206, sha(buf), spec['bytes']
                ):
                    raise ValueError('cached excerpt does not match the requested Range and hash')
                with (dst/spec['file']).open('xb') as f:
                    f.write(buf)
                rec.update(accepted, reused_from=source.name)
                continue
            if url in terminal:
                rec.update(state='skipped', reason=terminal[url])
                continue
            parsed = urlsplit(url)
            if url not in allowlist or parsed.scheme != 'https' or parsed.netloc != 'hf-mirror.com' or parsed.query or parsed.fragment:
                raise ValueError('outside the fixed mirror URL allowlist')
            room = spec['bytes']
            if prior + reserved + room >= LIMIT:
                raise ValueError('sample budget exhausted')
            reserved += room
            rec['reserved_bytes'] = room
            try:
                buf = request_range(session, spec, rec)
                rec.update(state='ok', consumed_bytes=len(buf), sha256=sha(buf))
                with (dst/spec['file']).open('xb') as f:
                    f.write(buf)
            except RangeRejected as exc:
                rec.update(state='rejected', reason=str(exc), consumed_bytes=exc.consumed)
                if rec.get('status') in (200, 301, 302, 303, 307, 308, 401, 403, 404, 429):
                    terminal[url] = f"earlier attempt on shard returned HTTP {rec['status']}"
            except requests.RequestException as exc:
                rec.update(state='network_error', reason=type(exc).__name__)
                terminal[url] = f'earlier attempt on shard: {type(exc).__name__}'
            print(f"{spec['file']} {rec.get('status', '-')} {rec['state']} {rec['consumed_bytes']} bytes", flush=True)
    return {'limit_bytes_exclusive': LIMIT, 'reserved_read_bytes': sum(r['reserved_bytes'] for r in log),
            'new_reserved_read_bytes': reserved, 'campaign_reserved_read_bytes': prior + reserved,
            'consumed_body_bytes': sum(r['consumed_bytes'] for r in log), 'requests': log}


def tables():
    source = TABLE_SOURCE.read_text(encoding='utf8')
    def get(name, n, dtype):
        m = re.search(r'GGML_TABLE_BEGIN\(\w+,\s*'+name+r',\s*\w+\)(.*?)GGML_TABLE_END\(\)', source, re.S)
        if not m:
            raise ValueError(f'missing ggml table {name}')
        a = [int(x, 0) for x in re.findall(r'0x[0-9a-fA-F]+|\b[0-9]+\b', m[1])]
        if len(a) != n:
            raise ValueError(f'unexpected table length: {name}')
        return np.array(a, dtype=dtype)
    g1 = get('iq1s_grid', 2048, '<u8').view(np.int8).reshape(2048, 8)
    g2 = get('iq2xxs_grid', 256, '<u8').view(np.uint8).reshape(256, 8)
    signs = get('ksigns_iq2xs', 128, np.uint8)
    independent = [i | ((i.bit_count() & 1) << 7) for i in range(128)]
    if not np.array_equal(signs, independent) or not np.isin(g1, [-1, 0, 1]).all() or not np.isin(g2, [8, 25, 43]).all():
        raise ValueError('lookup table consistency check failed')
    return g1, g2, signs


def decode(blob, ver, rows, cols, lookup):
    nbytes = FORMATS[ver][2]
    if cols % 256 or rows <= 0 or len(blob) != rows*(cols//256)*nbytes:
        raise ValueError('incorrect quantized sample length')
    p = np.frombuffer(blob, np.uint8).reshape(-1, nbytes)
    half = p[:, :2].copy().view('<f2').astype(np.float32).reshape(-1, 1, 1, 1)
    g1, g2, signs = lookup
    if ver == 'u':
        qh = p[:, 34:].copy().view('<u2').reshape(-1, 8)
        grid_id = p[:, 2:34].astype(np.uint16).reshape(-1, 8, 4)
        grid_id |= (((qh[..., None] >> np.array([0, 3, 6, 9], dtype=np.uint16)) & 7) << 8)
        offset = np.where(qh & 0x8000, np.float32(-0.125), np.float32(0.125))
        group_scale = 1 + 2*((qh >> 12) & 7)
        x = half * group_scale[..., None, None] * (g1[grid_id] + offset[..., None, None])
    else:
        sub = p[:, 2:].reshape(-1, 8, 8)
        meta = sub[..., 4:].copy().view('<u4').reshape(-1, 8)
        sign_id = (meta[..., None] >> np.array([0, 7, 14, 21], dtype=np.uint32)) & 127
        neg = (signs[sign_id][..., None] >> np.arange(8, dtype=np.uint8)) & 1
        scale = ((meta >> 28).astype(np.float32) + np.float32(0.5))*np.float32(0.25)
        x = half * scale[..., None, None] * g2[sub[..., :4]] * (1 - 2*neg.astype(np.int8))
    if not np.isfinite(x).all():
        raise ValueError('non-finite decoded values')
    return x.reshape(rows, cols)


def metrics(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    aa, bb = np.sum(a*a, axis=-1), np.sum(b*b, axis=-1)
    n = np.sqrt(aa*bb)
    cos = np.divide(np.sum(a*b, axis=-1), n, out=np.full_like(n, np.nan), where=n > 0)
    cos = np.clip(cos[np.isfinite(cos)], -1, 1)
    sq = np.sum((a-b)**2)
    energy = aa.sum() + bb.sum()
    return {'cosine_median': float(np.median(cos)) if cos.size else None,
            'cosine_p05': float(np.quantile(cos, 0.05)) if cos.size else None,
            'rmse': float(np.sqrt(sq/a.size)), 'n_vectors': int(a.shape[0]),
            'relative_rms_symmetric': float(np.sqrt(2*sq/energy)) if energy else 0.0,
            'rms_u': float(np.sqrt(aa.sum()/a.size)), 'rms_m': float(np.sqrt(bb.sum()/b.size))}


def analysis(groups, dst, trans):
    by_name = {r['file']: r for r in trans['requests']}
    lut = tables()
    rng = np.random.Generator(np.random.PCG64(SEED))
    activ = rng.standard_normal((128, 2304))
    activ /= np.linalg.norm(activ, axis=1, keepdims=True)
    result, bundle = [], {}
    for a, b, c in groups:
        layer, expert = a['layer'], a['expert']
        item = {'layer': layer, 'expert': expert, 'row0': a['row0'], 'paired_rows': ROWS, 'controls': {}}
        samples = {}
        for spec in (a, b, c):
            rec = by_name[spec['file']]
            if rec['state'] != 'ok':
                continue
            blob = (dst/spec['file']).read_bytes()
            if len(blob) != spec['bytes'] or sha(blob) != rec['sha256']:
                raise ValueError('raw excerpt no longer matches accepted response')
            samples[spec['role']] = decode(blob, spec['version'], spec['rows'], spec['shape'][0], lut)
        item['available'] = list(samples)
        if 'u' in samples and 'm' in samples:
            wa = samples['u']
            m_all = samples['m']
            ctrl = {'matched': m_all[:ROWS], 'row_plus_1': m_all[1:]}
            if 'm_wrong_expert' in samples:
                ctrl['wrong_expert'] = samples['m_wrong_expert']
            acts_u = activ @ wa.astype(np.float64).T
            prefix = f'L{layer:02d}_E{expert:03d}'
            bundle.update({f'{prefix}_weights_u': wa, f'{prefix}_output_u': acts_u})
            for name, wb in ctrl.items():
                acts_m = activ @ wb.astype(np.float64).T
                item['controls'][name] = {'weights': metrics(wa, wb), 'outputs': metrics(acts_u, acts_m)}
                bundle.update({f'{prefix}_weights_{name}': wb, f'{prefix}_output_{name}': acts_m})
        result.append(item)
    if bundle:
        bundle['activation_unit_l2'] = activ
    return result, bundle


def verify(groups, dst):
    audit = json.loads((dst/'transfers.json').read_bytes())
    request_count = 0
    assert audit['reserved_read_bytes'] == sum(r['reserved_bytes'] for r in audit['requests']) < LIMIT
    assert audit['consumed_body_bytes'] == sum(r['consumed_bytes'] for r in audit['requests']) < LIMIT
    for spec, r in zip((d for group in groups for d in group), audit['requests'], strict=True):
        assert (spec['file'], spec['url']) == (r['file'], r['url'])
        assert r['range'] == f"bytes={spec['start']}-{spec['end']}"
        assert 0 <= r['consumed_bytes'] <= r['reserved_bytes'] <= spec['bytes']+1
        exists = (dst/spec['file']).exists()
        assert exists == (r['state'] == 'ok')
        if exists:
            assert r['status'] == 206 and r['headers']['Content-Range'] == f"bytes {spec['start']}-{spec['end']}/{spec['size']}"
            assert r['consumed_bytes'] == spec['bytes']
            request_count += 1
    actual, bundle = analysis(groups, dst, audit)
    assert actual == json.loads((dst/'metrics.json').read_bytes())
    if bundle:
        with np.load(dst/'samples.npz', allow_pickle=False) as saved:
            assert set(saved.files) == set(bundle)
            for name, arr in bundle.items():
                np.testing.assert_array_equal(saved[name], arr)
    else:
        assert not (dst/'samples.npz').exists()
    print(f"verified excerpts={request_count} matched_groups={sum(bool(a['controls']) for a in actual)} "
          f"consumed_bytes={audit['consumed_body_bytes']} reserved_bytes={audit['reserved_read_bytes']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['plan', 'fetch', 'verify'])
    p.add_argument('directory', nargs='?')
    p.add_argument('--resume-from')
    args = p.parse_args()
    groups = plan()
    if args.mode == 'plan':
        print(json.dumps(groups, indent=2))
        return 0
    if not args.directory or not re.fullmatch(r'[A-Za-z0-9_-]+', args.directory):
        p.error('give a simple output directory name under quantcheck')
    dst = HERE/args.directory
    if args.mode == 'verify':
        verify(groups, dst)
        return 0
    resume = None
    if args.resume_from is not None:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', args.resume_from):
            p.error('give a simple source directory name under quantcheck')
        source = HERE/args.resume_from
        verify(groups, source)
        resume = source, json.loads((source/'transfers.json').read_bytes())
    _ = tables()
    dst.mkdir(exist_ok=False)
    json_out(dst/'manifest.json', {'groups': groups, 'lut_sha256': sha(TABLE_SOURCE.read_bytes()), 'seed': SEED,
                                   'planned_payload_bytes': sum(d['bytes'] for g in groups for d in g),
                                   'numpy_version': np.__version__, 'requests_version': requests.__version__})
    trans = fetch(groups, dst, resume=resume)
    json_out(dst/'transfers.json', trans)
    results, arrays = analysis(groups, dst, trans)
    json_out(dst/'metrics.json', results)
    if arrays:
        with (dst/'samples.npz').open('xb') as f:
            np.savez_compressed(f, **arrays)
    verify(groups, dst)
    return 0 if all(len(a['controls']) == 3 for a in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
