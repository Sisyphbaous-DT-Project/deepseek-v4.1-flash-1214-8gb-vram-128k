import argparse
import http.client
import json
import re
import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_retrieval import build_fixture, grade  # noqa: E402


def build_copy_fixture(tokenize, size, seed=1234, *, exact=False):
    """Template-continuation fixture: a repeated ledger whose tail asks for the next entry.

    The expected continuation (RX-16 onwards) appears verbatim earlier in the prompt, so
    prompt/suffix lookup or n-gram drafters can propose it without any draft weights.
    """
    del seed
    header = 'Laboratory registry. Each key has exactly one six-digit code.\n\n'
    entries = ''.join(
        f'Registry entry: key RX-{i:02d} has code {900000 + i * 271}. The entry was checked against the paper ledger.\n\n'
        for i in range(60)
    )
    base = tokenize(header + entries)
    tail_text = 'Registry entry: key RX-16 has code'
    tail = tokenize(tail_text)
    prompt = list(base)
    while len(prompt) + len(tail) < size:
        prompt.extend(base)
    if exact:
        # 保留完整的最后一份参考段，在前面裁去超出的重复部分。
        if size < len(base) + len(tail):
            raise ValueError("requested length cannot hold one reference block")
        prompt = prompt[-(size - len(tail)):]
    prompt.extend(tail)
    start_index = 16
    count = 6
    expected_lines = [
        f'Registry entry: key RX-{i:02d} has code {900000 + i * 271}.'
        for i in range(start_index, start_index + count)
    ]
    records = [
        dict(index=(start_index + k) % 60, line=line)
        for k, line in enumerate(expected_lines)
    ]
    return prompt, records


def grade_copy(text, records):
    first_value = 900000 + records[0]['index'] * 271
    m = re.match(r'\s*(\d{6})\.', text)
    first_ok = bool(m) and m.group(1) == str(first_value)
    matched = 1 if first_ok else 0
    pos = m.end() if first_ok else 0
    for r in records[1:]:
        idx = text.find(r['line'], pos)
        if idx < 0:
            break
        matched += 1
        pos = idx + len(r['line'])
    return dict(
        task='copy',
        content_correct=matched,
        total=len(records),
        by_position={r['line']: (r['line'] in text) for r in records},
        order_ok=matched > 1,
        first_value_ok=first_ok,
        expected_lines=[r['line'] for r in records],
        text=text,
    )


def run_fixture(port, run, task, size, n_predict, timeout_s):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout_s)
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
        if task == 'retrieval':
            prompt, records = build_fixture(tokenize, size, 1234)
        elif task in ('copy', 'copy-exact'):
            prompt, records = build_copy_fixture(tokenize, size, 1234, exact=task == 'copy-exact')
        else:
            raise ValueError(f'unsupported task {task}')
        text = json.load(post('/detokenize', {'tokens': prompt}))['content']
        (run / 'prompt-source.txt').write_text(text, encoding='utf-8')
        archive('answers.json', records)
        if task in ('retrieval', 'copy-exact') and len(prompt) != size:
            raise RuntimeError('incorrect fixture size', len(prompt), size)
        if task in ('copy', 'copy-exact'):
            for r in records:
                if text.count(r['line']) == 0:
                    raise RuntimeError('expected continuation line missing from prompt', r)
            if not text.endswith('Registry entry: key RX-16 has code'):
                raise RuntimeError('unexpected copy prompt tail', repr(text[-80:]))
        payload = dict(
            prompt=prompt, n_predict=n_predict, temperature=0, stream=True,
            cache_prompt=False, return_tokens=True, seed=1234,
            stop=['\n\n'] if task == 'retrieval' else [],
        )
        archive('request.json', payload)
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
    if t['prompt_n'] != len(prompt) or t['cache_n'] != 0 or final.get('truncated', False):
        raise RuntimeError('engine did not evaluate the complete fresh prompt', t)
    output = ''.join(chunks)
    if task == 'retrieval':
        score = dict(grade(output, records), task='retrieval')
    else:
        score = grade_copy(output, records)
    if task == 'copy-exact':
        score['by_position'][records[0]['line']] = score['first_value_ok']
    score.update(
        task=task, requested_size=size, actual_size=len(prompt),
        first_token_s=first,
        wall_s=wall,
        token_ids=ids,
        stop_type=final.get('stop_type'),
        engine=t,
        draft_n=t.get('draft_n'),
        draft_n_accepted=t.get('draft_n_accepted'),
    )
    archive('spec-score.json', score)
    summary = {k: v for k, v in score.items() if k not in ('token_ids',)}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('port', type=int)
    parser.add_argument('run', type=Path)
    parser.add_argument('task', choices=('retrieval', 'copy', 'copy-exact'))
    parser.add_argument('size', type=int)
    parser.add_argument('--n-predict', type=int, default=None)
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    n_predict = args.n_predict if args.n_predict is not None else {'retrieval': 48, 'copy': 96, 'copy-exact': 128}[args.task]
    run_fixture(args.port, args.run, args.task, args.size, n_predict, args.timeout)
