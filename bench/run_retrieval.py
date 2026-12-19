import argparse
import http.client
import json
import random
import re
from pathlib import Path
from time import monotonic


TIMEOUTS = {2048: 210, 8192: 600, 16384: 900, 32768: 1800, 65536: 3600, 131072: 7200, 262144: 14400}
EXTENDED_TIMEOUTS = {65536: 5400, 131072: 14400}


def retrieval_timeouts(size, profile='baseline'):
    if profile == 'baseline' and size in TIMEOUTS:
        idle = TIMEOUTS[size]
        return idle, 300 if size == 2048 else idle + 120
    if profile == 'extended' and size in EXTENDED_TIMEOUTS:
        idle = EXTENDED_TIMEOUTS[size]
        return idle, idle + 120
    raise ValueError(f'unsupported timeout profile {profile!r} for {size} tokens')


def context_size(size):
    if size not in TIMEOUTS:
        raise ValueError(f'unsupported retrieval length: {size}')
    return size * 2 if size <= 16384 else size + 1024


def build_fixture(tokenize, size, seed):
    context_size(size)
    rng = random.Random(seed)
    values = rng.sample(range(200000, 900000), 4)
    names = ('early', 'boundary', 'middle', 'late')
    early = size // 20
    boundary = ((early + 4) // 512 + 1) * 512
    starts = (early, boundary - 4, size // 2, 19 * size // 20)
    prompt = tokenize('Laboratory registry. Each key has exactly one six-digit code.\n', True)
    filler = tokenize(''.join(
        f'\nRegistry entry: key RX-{i:02d} has code {900000 + i * 271}. The entry was checked against the paper ledger.\n'
        for i in range(60)
    ))
    records = []
    for idx, (name, start, value) in enumerate(zip(names, starts, values, strict=True)):
        key = f'QX-{(idx + 1) * 17}'
        row = tokenize(f'\n\nRegistry entry: key {key} has code {value}.\n\n')
        if len(prompt) > start or not filler:
            raise RuntimeError(f'cannot position {name} at offset {start}')
        gap = start - len(prompt)
        prompt.extend((filler * (gap // len(filler) + 1))[:gap])
        prompt.extend(row)
        records.append(dict(name=name, key=key, value=str(value), start=start, end=len(prompt)))
    if not records[1]['start'] < boundary < records[1]['end']:
        raise RuntimeError(f'boundary row does not span position {boundary}')
    keys = ', '.join(r['key'] for r in records)
    suffix = tokenize(f'\n\nLookup keys: {keys}. Copy their codes in this order. Only give the numbers, separated by |.\nValues:')
    gap = size - len(prompt) - len(suffix)
    if gap < 0:
        raise RuntimeError('question does not fit in the requested length')
    prompt.extend((filler * (gap // len(filler) + 1))[:gap])
    prompt.extend(suffix)
    return prompt, records


def grade(text, records):
    parts = [p.strip() for p in text.strip().split('|')]
    scores = {
        r['name']: i < len(parts) and parts[i] == r['value']
        for i, r in enumerate(records)
    }
    code = r'[0-9]{6}'
    sequence = code + rf'(?:[ \t]*\|[ \t]*{code})' + '{' + str(len(records) - 1) + '}'
    lists = re.findall(rf'(?:^[ \t]*|(?<!\w)(?:Output|Values|Answer):[ \t]*)({sequence})[.!]?[ \t]*$', text, re.M)
    ordered = [[p.strip() for p in line.split('|')] for line in lists]
    content_scores = {}
    for i, r in enumerate(records):
        key = re.escape(r['key'])
        keyed = re.findall(rf'(?<![\w-]){key}[ \t]*[=:][ \t]*({code})(?!\w)', text)
        candidates = set(keyed) | {line[i] for line in ordered}
        content_scores[r['name']] = candidates == {r['value']}
    return dict(correct=sum(scores.values()), total=len(records), by_position=scores,
                format_ok=len(parts) == len(records) and all(re.fullmatch(code, p) for p in parts),
                content_correct=sum(content_scores.values()), content_by_position=content_scores,
                values_present={r['name']: bool(re.search(r'(?<![0-9])' + r['value'] + r'(?![0-9])', text)) for r in records})


def run_fixture(port, run, size, prepare_only=False, *, timeout_profile='baseline'):
    ctx = context_size(size)
    if prepare_only and timeout_profile != 'baseline':
        raise ValueError('prepare-only uses the baseline timeout profile')
    idle_s, total_s = retrieval_timeouts(size, timeout_profile)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=idle_s)
    headers = {'Content-Type': 'application/json'}

    def post(path, body):
        conn.request('POST', path, json.dumps(body, separators=(',', ':')), headers)
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(path, res.status, res.read().decode(errors='replace'))
        return res

    def tokenize(text, bos=False):
        return json.load(post('/tokenize', dict(content=text, add_special=bos, parse_special=False)))['tokens']

    def archive(name, value):
        (run / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    try:
        if timeout_profile == 'extended':
            archive('request-timeouts.json', dict(profile=timeout_profile, socket_idle_s=idle_s, outer_limit_s=total_s))
        prompt, records = build_fixture(tokenize, size, 1234)
        text = json.load(post('/detokenize', {'tokens': prompt}))['content']
        (run / 'prompt-source.txt').write_text(text, encoding='utf-8')
        question = text.split('Lookup keys:', 1)[1]
        for r in records:
            if text.count(r['value']) != 1 or r['value'] in question or r['key'] not in question:
                raise RuntimeError('ambiguous answer or malformed question', r)
        archive('answers.json', records)
        payload = dict(prompt=prompt, n_predict=48, temperature=0, stream=True,
                       cache_prompt=False, return_tokens=True, seed=1234, stop=['\n\n'])
        archive('request.json', payload)
        if prepare_only:
            receipt = dict(input=len(prompt), context_target=ctx, answers=records)
            archive('fixture-prepared.json', receipt)
            print(json.dumps(receipt, ensure_ascii=False))
            return
        start = monotonic()
        res = post('/completion', payload)
        if 'text/event-stream' not in (res.getheader('Content-Type') or ''):
            raise RuntimeError('completion did not return a token stream')
        chunks, ids, first, final = [], [], None, None
        with (run / 'response.sse').open('wb') as raw:
            for line in res:
                raw.write(line)
                if not line.startswith(b'data:') or line[5:].strip() in (b'', b'[DONE]'):
                    continue
                part = json.loads(line[5:])
                if part.get('stop'):
                    final = part
                else:
                    chunks.append(part.get('content', ''))
                    ids.extend(part.get('tokens', []))
                    if first is None and (part.get('tokens') or part.get('content')):
                        first = monotonic() - start
        wall = monotonic() - start
    finally:
        conn.close()
    if final is None:
        raise RuntimeError('no terminal completion event')
    archive('completion.json', final)
    t = final['timings']
    if t['prompt_n'] != size or t['cache_n'] != 0 or final.get('truncated', False):
        raise RuntimeError('engine did not evaluate the complete fresh prompt', t)
    output = ''.join(chunks)
    score = dict(grade(output, records), text=output, first_token_s=first, wall_s=wall,
                 token_ids=ids, stop_type=final.get('stop_type'), engine=t)
    archive('retrieval-score.json', score)
    print(json.dumps({key: val for key, val in score.items() if key != 'token_ids'}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('port', type=int)
    parser.add_argument('run', type=Path)
    parser.add_argument('size', type=int, choices=TIMEOUTS)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--timeout-profile', choices=('baseline', 'extended'), default='baseline')
    args = parser.parse_args()
    run_fixture(args.port, args.run, args.size, args.prepare_only, timeout_profile=args.timeout_profile)
