"""独立整数/集合见证；只使用 Python 标准库。"""

import json
from pathlib import Path


def window(p, w):
    return range(max(0, p - w + 1), p + 1)


def row_closure(n, w, d, logits, terminal=(), taps=None, cached_raw=()):
    taps = {} if taps is None else taps
    pset = set(terminal)
    f, r, h = [{} for _ in range(3)]
    need = set(logits)
    for j in reversed(range(d)):
        f[j] = need
        r[j] = pset | {q for p in need for q in window(p, w)}
        h[j] = need | set(taps.get(j, ())) | {q for q in r[j] if (j, q) not in cached_raw}
        need = h[j]
    assert all(0 <= p < n for rows in h.values() for p in rows)
    return f, r, h


def graph_closure(w, d, logits, terminal, taps, cache, sources):
    roots = [('F', d-1, p) for p in logits]
    roots += [('R', j, p) for j in range(d) for p in terminal]
    roots += [('X', j, p) for j, rows in taps.items() for p in rows]
    seen = set()
    work = roots[:]
    while work:
        node = kind, j, p = work.pop()
        if node in seen:
            continue
        seen.add(node)
        if node in cache:
            continue
        same = ('X', j, p)
        if kind == 'X' and j:
            work.append(('F', j-1, p))
        if kind == 'R' or kind == 'C':
            work.append(same)
        if kind == 'T':
            work.append(same)
            if j:
                work.append(('C', 0, p))
        if kind == 'F':
            work += [same, ('T', max(s for s in sources if s <= j), p)]
            work += [('R', j, q) for q in window(p, w)]
    return seen


def exhaustive():
    count = 0
    for n in range(1, 8):
        for w in range(2, 6):
            for d in (1, 3, 6):
                for mask in range(1 << n):
                    m = [p for p in range(n) if mask >> p & 1]
                    a = (mask + w) % (n+1)
                    raw = {(j, p) for j in range(d) for p in range(max(0, a-w+1), a)}
                    terminal = range(max(0, n-w+1), n) if mask & 1 else ()
                    tap = {d-1: [a % n]} if mask & 2 else {}
                    f, r, h = row_closure(n, w, d, m, terminal, tap, raw)
                    seen = graph_closure(w, d, m, terminal, tap,
                                         {('R', j, p) for j, p in raw}, tuple(range(0, d, 2)))
                    for kind, rows in zip(('F', 'R', 'X'), (f, r, h)):
                        assert {(k, j, p) for j in rows for p in rows[j] for k in [kind]} == {
                            (k, j, p) for k, j, p in seen if k == kind}
                    count += 1
    return count


def counts(n, w, d, m, p=(), taps=None, cached_raw=()):
    f, r, h = row_closure(n, w, d, m, p, taps, cached_raw)
    return {'local_boundary': len(h[0]), 'complete_rows': sum(map(len, f.values())),
            'raw_dependencies': sum(map(len, r.values())),
            'raw_new': sum((j, q) not in cached_raw for j in r for q in r[j])}


def suffix(n, width):
    return range(max(0, n-width), n)


def candidates(score, valid, size=2, k=2):
    maxes = {b: max(score[b*size:min(valid, b*size+size)]) for b in range((valid+size-1)//size)}
    if valid:
        maxes[(valid-1)//size] = float('inf')
    return sorted(sorted(maxes, key=lambda b: (-maxes[b], b))[:k])


def witness():
    n, w, d = 20, 4, 3
    m = [n-1]
    p = suffix(n, w+2)
    _, _, h = row_closure(n, w, d, m, p)
    start = min(h[0])
    x = [int(i == start) for i in range(n)]

    def value(seq):
        keys = []
        for _ in range(d):
            keys.append(list(seq))
            seq = [seq[max(0, i-w+1)] + seq[i] for i in range(n)]
        return seq[n-1], keys[-1][p.start]

    baseline = value(x)
    x[start] = 0
    clipped = value(x)
    assert baseline == (0, 1) and clipped == (0, 0)
    src = [96, 0, 1, 0, 0, 0]
    nxt = [0, 95, 1000, 0, 3, 80]
    blocks = candidates(src, 5)
    selected = max((i for i in range(5) if i//2 in blocks), key=nxt.__getitem__)
    assert blocks == [0, 2] and selected == 1
    assert max(range(5), key=src.__getitem__) == 0 and max(range(5), key=nxt.__getitem__) == 2
    ring = {i % 6: i for i in range(14)}
    assert ring[7 % 6] == 13
    c2 = [(2+8)//2, (4+6)//2], [(2+20)//2, (4+20)//2]
    assert c2 == ([5, 5], [11, 12])
    # 完整 F 命中时，独立源 T 的 query 依旧可以激活 X，而不要求重新算该位置的 F。
    seen = graph_closure(2, 3, [3], (), {}, {('F', 1, 3)}, (0, 1))
    assert ('T', 1, 3) in seen and ('X', 1, 3) in seen and ('C', 0, 3) in seen
    return {'lose_one_boundary': start, 'last_logit_first_bad_raw_full': baseline,
            'last_logit_first_bad_raw_dropped': clipped, 'candidate_blocks': blocks,
            'candidate_later_top1': selected, 'ring_expected_replaced_by': [7, ring[7 % 6]],
            'C2_before_and_after_replacement': c2}


def chunk_and_branch_checks():
    seq = [7, -2, 3, 8, -4, 5, 12, -10, 9]

    def reference(xs):
        return [2*xs[i]+xs[i+1] for i in range(0, len(xs)-1, 2)]

    def append(rows, carry, chunk):
        rows = list(rows)
        for x in chunk:
            if carry is None:
                carry = x
            else:
                rows.append(2*carry+x)
                carry = None
        return rows, carry

    chunks_checked, forks_checked = 0, 0
    for mask in range(1 << (len(seq)-1)):
        rows, carry, a = [], None, 0
        for end in range(1, len(seq)+1):
            if end == len(seq) or mask >> (end-1) & 1:
                rows, carry = append(rows, carry, seq[a:end])
                assert rows == reference(seq[:end])
                assert carry == (seq[end-1] if end % 2 else None)
                a = end
        chunks_checked += 1
        for cutoff in range(len(seq)+1):
            tail = [17, 19, -13]
            private, _ = append(rows[:cutoff//2], seq[cutoff-1] if cutoff % 2 else None, tail)
            assert private == reference(seq[:cutoff] + tail) and rows == reference(seq)
            forks_checked += 1
    return {'all_chunk_partitions': chunks_checked, 'cutoff_plus_replacement': forks_checked}


def main():
    n, w, d, b = 131072, 128, 20, 6
    m = [n-1]
    cases = {
        'last_only': counts(n, w, d, m),
        'last_then_append_at_any_rewind': counts(n, w, d, m, suffix(n, w-1+b)),
        'last_and_134_raw': counts(n, w, d, m, suffix(n, w+b)),
        'all_rewind_logits_then_append': counts(n, w, d, suffix(n, b+1), suffix(n, w-1+b)),
        'logits_4095_and_last': counts(n, w, d, [4095, n-1]),
        'last_512_append_with_exact_cut': counts(n, w, d, m, suffix(n, w-1), cached_raw={
            (j, p) for j in range(d) for p in range(n-512-w+1, n-512)}),
    }
    assert [cases[k]['local_boundary'] for k in list(cases)[:4]] == [2541, 2546, 2547, 2547]
    assert [cases[k]['complete_rows'] for k in list(cases)[:4]] == [24150, 24245, 24264, 24270]
    assert [cases[k]['raw_new'] for k in list(cases)[:4]] == [26690, 26790, 26810, 26810]
    f, _, _ = row_closure(n, w, d, m, suffix(n, w+b))
    sources = list(range(0, d, 4))
    rows = {s+20: set.union(*(f[j] for j in range(s, s+4))) for s in sources}
    cap = 2048*8
    pairs = lambda p: min(p+1, cap-8+1+p % 8)
    scores = {layer: {'queries': len(q), 'causal_dense': sum(p+1 for p in q),
                      'causal_candidate': sum(p+1 if layer == 20 else pairs(p) for p in q)}
              for layer, q in rows.items()}
    out = {'exhaustive_set_vs_graph_cases': exhaustive(), 'witnesses': witness(),
           'chunk_and_branch_checks': chunk_and_branch_checks(), 'N_131072': cases,
           'index_scores_last_plus_134_raw': scores, 'candidate_query_rows': len(set.union(*(rows[s] for s in (24, 28, 32, 36)))),
           'index_score_totals': {mode: sum(row[mode] for row in scores.values())
                                  for mode in ('causal_dense', 'causal_candidate')},
           'full_C1_new_main_plus_index_rows': 2*n, 'full_C2_main_plus_index_rows': 2*3*(n//2)}
    text = json.dumps(out, indent=2)
    Path(__file__).with_name('results.json').write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
