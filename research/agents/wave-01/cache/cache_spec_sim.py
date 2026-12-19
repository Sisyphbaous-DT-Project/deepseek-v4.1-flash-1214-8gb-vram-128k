"""Single-thread, standard-library synthetic MoE cache/speculation simulator."""


def self_test():
    from itertools import product
    from functools import lru_cache

    tests = ('capacity', 'routes', 'online', 'belady', 'trained',
             'rank_rows', 'spec_rows', 'prefetch_threshold', 'write_csv')
    missing = [name for name in tests if not callable(globals().get(name))]
    assert not missing, f'expected simulation entry points are missing: {missing}'
    assert capacity(2) == 286 and capacity(24) == 3435
    for kind in ('uniform', 'zipf12', 'markov', 'migration', 'layered'):
        trace = routes(kind, 21, 6, switch=3)
        assert trace == routes(kind, 21, 6, switch=3)
        assert len(trace) == 6 * 240
        for i in range(0, len(trace), 6):
            assert len(set(trace[i:i+6])) == 6
            assert all(e // 384 == (i // 6) % 40 for e in trace[i:i+6])
    assert online('lru', (0, 1, 0, 2, 1), 2) == [0, 0, 1, 0, 0]
    assert online('lfu', (0, 0, 1, 2, 0), 2) == [0, 1, 0, 0, 1]
    assert online('admit', (0, 0, 1, 1, 1, 1), 1) == [0, 1, 0, 0, 0, 1]
    assert online('layer_lru', (0, 384, 0), (1,) * 40) == [0, 0, 1]
    assert online('lru', (0, 1, 0), 1, bypass=(1, 2)) == [0, 0, 1]
    for trace in product(range(3), repeat=5):
        for space in (1, 2):
            for allow in (False, True):
                @lru_cache(None)
                def brute(i, contents):
                    if i == len(trace):
                        return 0
                    x = trace[i]
                    if x in contents:
                        return 1 + brute(i+1, contents)
                    choices = ([contents] if allow else [])
                    choices += ([contents | {x}] if len(contents) < space else
                                [(contents - {y}) | {x} for y in contents])
                    return max(brute(i+1, c) for c in choices)
                assert sum(belady(trace, space, allow)) == brute(0, frozenset())
    cap, pins = trained([0] * 20 + [1] * 10 + [384] * 20, 286)
    assert sum(cap) == len(pins) == 286 and min(cap) >= 6 and {0, 1, 384} <= pins
    rank = list(rank_rows(1, 256))
    assert all(row['percent_full_picks_kept'] <= 100 for row in rank)
    assert all(row['naive_iid_full_pct'] > row['actual_full_pct']
               for row in rank if row['gib'] == 2 and row['alpha'] == 1.2)
    spec = list(spec_rows(1, 12))
    assert all(row['expected_output'] == 1 and row['io_amp'] == 1
               for row in spec if row['gamma'] == 0)
    assert all(row['full_union'] >= row['useful_union'] >= 240 for row in spec)
    assert abs(prefetch_threshold(.5, 1, .1) - .7333333333) < 1e-8
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        p = Path(tmp) / 'test.csv'
        write_csv(p, [{'a': 1, 'b': 2}])
        with p.open(encoding='utf-8-sig', newline='') as f:
            assert list(csv.DictReader(f)) == [{'a': '1', 'b': '2'}]
    print('self-test PASS: capacity, trace, online, exhaustive Belady, allocation, rank, speculation, prefetch, CSV')


import argparse
from array import array
from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
import csv
from functools import cache
from heapq import heapify, heappop, heappush
from itertools import accumulate, chain
from pathlib import Path
from random import Random
from time import perf_counter, process_time


LAYERS, EXPERTS, TOP = 40, 384, 6
N = LAYERS * EXPERTS
STEP = LAYERS * TOP
TOTAL = 115228016640
BLOCK, rem = divmod(TOTAL, N)
assert rem == 0
GIBS = range(2, 25, 2)
GAMMAS = (0, 1, 2, 4, 6, 8, 12, 15)
ALPHA = dict(zipf08=.8, zipf12=1.2, zipf16=1.6, markov=1.2, migration=1.2)
POLICIES = ('lru', 'lfu', 'admit', 'equal_lru', 'layer_lru', 'train_static',
            'belady', 'belady_bypass')


def capacity(gib):
    return gib * 2**30 // BLOCK


@cache
def cdf(alpha):
    return tuple(accumulate((j + 1) ** -alpha for j in range(EXPERTS)))


def choose(rng, weights, old=(), keep=0., shift=0, ranks=EXPERTS):
    if weights is None and not keep:
        return rng.sample(range(ranks), TOP)
    selected = [x for x in old if rng.random() < keep] if keep else []
    # Rejecting already-selected IDs is exact sequential PPS without replacement.
    total = weights[ranks - 1] if weights is not None else None
    while len(selected) < TOP:
        rank = (rng.randrange(ranks) if weights is None else
                bisect_right(weights, rng.random() * total, 0, ranks))
        x = (rank + shift) % EXPERTS
        if x not in selected:
            selected.append(x)
    rng.shuffle(selected)
    return selected


def routes(kind, seed, tokens, switch=None, task=0, cutoff=EXPERTS):
    rng = Random(seed)
    old = [()] * LAYERS
    if kind == 'layered':
        tables = [cdf(a) if a else None for a in (0, .7, 1.2, 1.7) for _ in range(10)]
    else:
        tables = [cdf(ALPHA[kind]) if kind in ALPHA else None] * LAYERS
    retain = .55 if kind in ('markov', 'migration') else 0.
    out = array('H')
    for t in range(tokens):
        if t == switch and kind == 'migration':
            task ^= 1
            old = [()] * LAYERS
        for layer, weights in enumerate(tables):
            block = choose(rng, weights, old[layer], retain, task*137, cutoff)
            old[layer] = block
            offset = layer * EXPERTS
            out.extend(offset + x for x in block)
    return out


def online(policy, trace, slots, bypass=(0, 0), grouped=STEP):
    hits = bytearray(len(trace))
    a, b = bypass
    if policy in ('layer_lru', 'equal_lru'):
        buckets = [OrderedDict() for _ in slots]
        for i, x in enumerate(trace):
            layer = x // EXPERTS
            bucket, cap = buckets[layer], slots[layer]
            if x in bucket:
                hits[i] = 1
                if not a <= i < b:
                    bucket.move_to_end(x)
            elif not a <= i < b:
                if len(bucket) == cap:
                    bucket.popitem(last=False)
                bucket[x] = None
    elif policy == 'lfu':
        resident, heap = {}, []
        for i, x in enumerate(trace):
            v = resident.get(x)
            hits[i] = v is not None
            if a <= i < b:
                continue
            if v is None and len(resident) == slots:
                while True:
                    freq, ts, victim = heappop(heap)
                    if resident.get(victim) == (freq, ts):
                        del resident[victim]
                        break
            f = 1 if v is None else v[0] + 1
            resident[x] = (f, i)
            heappush(heap, (f, i, x))
            if len(heap) > 2 * slots:
                heap = [(c, t, key) for key, (c, t) in resident.items()]
                heapify(heap)
    else:
        resident = OrderedDict()
        count = [0] * N if policy == 'admit' else None
        window = 64 * grouped
        admitted_stream_refs = 0
        for i, x in enumerate(trace):
            hit = x in resident
            hits[i] = hit
            if a <= i < b:
                continue
            if count is not None:
                if admitted_stream_refs and admitted_stream_refs % window == 0:
                    count = [v // 2 for v in count]
                admitted_stream_refs += 1
                count[x] += 1
            if hit:
                resident.move_to_end(x)
                continue
            if len(resident) == slots:
                if count is not None and count[x] <= count[next(iter(resident))]:
                    continue
                resident.popitem(last=False)
            resident[x] = None
    return list(hits)


def next_uses(trace):
    end = len(trace)
    upcoming = array('I', [end]) * end
    last = [end] * N
    for i in range(end - 1, -1, -1):
        x = trace[i]
        upcoming[i], last[x] = last[x], i
    return upcoming


def belady(trace, slots, allow_bypass, future=None):
    future = next_uses(trace) if future is None else future
    resident, heap = {}, []
    end = len(trace)
    hits = bytearray(end)
    for i, (x, nxt) in enumerate(zip(trace, future)):
        if x in resident:
            hits[i] = 1
        elif allow_bypass and nxt == end:
            continue
        elif len(resident) == slots:
            while resident.get(heap[0][1]) != -heap[0][0]:
                heappop(heap)
            if allow_bypass and nxt >= -heap[0][0]:
                continue
            del resident[heappop(heap)[1]]
        resident[x] = nxt
        heappush(heap, (-nxt, x))
        if len(heap) > 2 * slots:
            heap = [(-n, y) for y, n in resident.items()]
            heapify(heap)
    return hits


def equal(slots):
    q, r = divmod(slots, LAYERS)
    return tuple(q + int(j < r) for j in range(LAYERS))


def trained(trace, slots):
    counts = Counter(trace)
    ranked = [sorted(range(l*EXPERTS, (l+1)*EXPERTS),
                     key=lambda x: (-counts[x], x)) for l in range(LAYERS)]
    heads = {x for row in ranked for x in row[:TOP]}
    excess = sorted((-counts[x], rank, l, x) for l, row in enumerate(ranked)
                    for rank, x in enumerate(row) if rank >= TOP)
    extra = excess[:slots - STEP]
    heads.update(x for _, _, _, x in extra)
    quotas = [TOP] * LAYERS
    for _, _, l, _ in extra:
        quotas[l] += 1
    return tuple(quotas), heads


def summarize(hits, start, end):
    n = end - start
    missed = n - sum(hits[start:end])
    return 100 * (n - missed) / n, missed * BLOCK / (n / STEP) / 1e9


def cache_rows(seed, tokens):
    warm = 128
    for kind in ('uniform', 'zipf08', 'zipf12', 'zipf16', 'markov', 'migration', 'layered'):
        trace = routes(kind, seed, tokens + warm, switch=warm + tokens//2)
        start, mid, end = warm*STEP, (warm + tokens//2)*STEP, len(trace)
        prev = {p: 0. for p in POLICIES}
        future = next_uses(trace)
        for g in GIBS:
            c = capacity(g)
            q, pins = trained(trace[:start], c)
            for p in POLICIES:
                if p.startswith('belady'):
                    hits = belady(trace, c, p == 'belady_bypass', future)
                elif p == 'train_static':
                    hits = bytearray(x in pins for x in trace)
                else:
                    slots = equal(c) if p == 'equal_lru' else q if p == 'layer_lru' else c
                    hits = online(p, trace, slots)
                h, gb = summarize(hits, start, end)
                yield dict(seed=seed, workload=kind, gib=g, slots=c, policy=p,
                           train_tokens=warm, eval_tokens=tokens, hit_pct=h,
                           delta_pp_per_gib=(h-prev[p])/2, miss_GB_per_token=gb,
                           first_half_pct=summarize(hits, start, mid)[0],
                           late_half_pct=summarize(hits, mid, end)[0],
                           post_mid_first16_pct=summarize(hits, mid, mid+16*STEP)[0],
                           quota_min=min(q) if p == 'layer_lru' else '',
                           quota_max=max(q) if p == 'layer_lru' else '',
                           quota_by_layer=' '.join(map(str, q)) if p == 'layer_lru' else '')
                prev[p] = h


def warm_rows(seed):
    warm, prefill, eval_n = 128, 64, 128
    for kind in ('zipf12', 'markov'):
        prior_a = routes(kind, seed+100, warm, task=0)
        prior_b = routes(kind, seed+100, warm, task=1)
        prompt = routes('zipf12', seed+200, prefill, task=0)
        # Layer-major prompt with exact demand dedup; bypass variant freezes cache/metadata.
        prompt = array('H', chain.from_iterable(dict.fromkeys(
            x for t in range(l*TOP, len(prompt), STEP) for x in prompt[t:t+TOP])
            for l in range(LAYERS)))
        target = routes(kind, seed+300, eval_n, task=1)
        for p in ('lru', 'lfu', 'admit'):
            for g in GIBS:
                for mode, prefix, bypass in (
                    ('cold', array('H'), (0, 0)), ('same', prior_b, (0, 0)),
                    ('other', prior_a, (0, 0)), ('same_other_prefill', prior_b+prompt, (0, 0)),
                    ('same_other_prefill_bypass', prior_b+prompt,
                     (len(prior_b), len(prior_b)+len(prompt))),
                ):
                    start = len(prefix)
                    hits = online(p, prefix+target, capacity(g), bypass=bypass)
                    hit, gb = summarize(hits, start, len(hits))
                    prompt_reads = (len(prompt)-sum(hits[len(prior_b):start])) if 'prefill' in mode else 0
                    yield dict(seed=seed, workload=kind, policy=p, gib=g, mode=mode,
                               eval_tokens=eval_n, history_refs=start,
                               history_miss_GB=(start-sum(hits[:start]))*BLOCK/1e9,
                               prompt_unique=len(prompt) if 'prefill' in mode else 0,
                               prompt_miss_GB=prompt_reads*BLOCK/1e9,
                               first16_hit_pct=summarize(hits, start, start+16*STEP)[0],
                               next32_hit_pct=summarize(hits, start+16*STEP, start+48*STEP)[0],
                               entire_eval_hit_pct=hit, eval_miss_GB_per_token=gb,
                               prompt_plus_eval_GB=prompt_reads*BLOCK/1e9+gb*eval_n)


def rank_rows(seed, tokens):
    for kind in ('zipf08', 'zipf12', 'zipf16'):
        full = routes(kind, seed, tokens)
        exact = Counter(x % EXPERTS for x in full)
        exact = [0, *accumulate(exact[j] for j in range(EXPERTS))]
        weights = (0., *cdf(ALPHA[kind]))
        for cutoff in (32, 64, 128, EXPERTS):
            ranks = full if cutoff == EXPERTS else routes(kind, seed, tokens, cutoff=cutoff)
            redrawn = Counter(x % EXPERTS for x in ranks)
            redrawn = [0, *accumulate(redrawn[j] for j in range(EXPERTS))]
            for g in GIBS:
                q = equal(capacity(g))
                true = sum(exact[x] for x in q) / (LAYERS*exact[-1])
                cond = sum(exact[min(x, cutoff)] for x in q) / (LAYERS*exact[cutoff])
                redraw = sum(redrawn[min(x, cutoff)] for x in q) / (LAYERS*redrawn[-1])
                yield dict(seed=seed, alpha=ALPHA[kind], cutoff_rank=cutoff, gib=g,
                           actual_full_pct=100*true, censored_head_only_pct=100*cond,
                           redraw_truncated_pct=100*redraw,
                           censor_bias_pp=100*(cond-true), redraw_bias_pp=100*(redraw-true),
                           percent_full_picks_kept=100*exact[cutoff]/exact[-1],
                           naive_iid_full_pct=100*sum(weights[x] for x in q)/(LAYERS*weights[-1]),
                           naive_iid_truncated_pct=100*sum(weights[min(x, cutoff)] for x in q)
                                                        /(LAYERS*weights[cutoff]))


PROFILES = {
    'dspark_like': (1., (.85, .81, .78, .76, .73, .70, .68, .66, .64, .62, .60, .58, .56, .54, .52)),
    'lookup_copy': (.70, (.91, .91, .89, .88, .86, .84, .82, .80, .78, .76, .74, .72, .70, .68, .66)),
    'lookup_open': (.25, (.48, .43, .39, .35, .32, .29, .26, .24, .22, .20, .18, .16, .14, .12, .10)),
}


def spec_rows(seed, rounds):
    for profile_index, (profile, (offer, rates)) in enumerate(PROFILES.items()):
        survival = tuple(accumulate(rates, lambda a, b: a*b, initial=1.))
        for mode_index, mode in enumerate(('uniform', 'zipf12', 'markov', 'markov_wrong')):
            rng = Random(seed+1000*profile_index+100*mode_index)
            tables = None if mode == 'uniform' else cdf(1.2)
            stable_keep = .55 if mode.startswith('markov') else 0.
            caches = (0, 8, 16, 24)
            quotas = [(0,)*LAYERS if not g else equal(capacity(g)) for g in caches]
            sums = defaultdict(lambda: [0]*8)
            for _ in range(rounds):
                offered = rng.random() < offer
                u = rng.random()
                accepted = sum(u < s for s in survival[1:]) if offered else 0
                max_rows = 16 if offered else 1
                for layer in range(LAYERS):
                    seen = set()
                    old = ()
                    m, useful = [0]*4, [0]*4
                    for j in range(max_rows):
                        wrong = mode == 'markov_wrong' and j > accepted
                        keep = .15 if wrong else stable_keep
                        block = choose(rng, tables, old, keep, 137 if wrong else 0)
                        old = block
                        new = [x for x in block if x not in seen]
                        seen.update(new)
                        if j == accepted:
                            good_unique = len(seen)
                        for i, q in enumerate(quotas):
                            new_m = sum(x >= q[layer] for x in new)
                            m[i] += new_m
                            if j <= accepted:
                                useful[i] = m[i]
                            if j == 0:
                                sums[0, i][3] += new_m
                            if offered and j in GAMMAS and j:
                                s = sums[j, i]
                                s[0] += len(seen)
                                s[1] += len(seen) if j <= accepted else good_unique
                                s[2] += m[i]
                                s[4] += useful[i]
                                s[5] += TOP*(j+1)
                                s[6] += min(j, accepted)+1
                                if j == 1:
                                    s[7] += TOP-len(new)
                    for i in range(len(caches)):
                        s = sums[0, i]
                        s[0] += TOP
                        s[1] += TOP
                        s[5] += TOP
                        s[6] += 1
                        if not offered:
                            for gamma in GAMMAS[1:]:
                                r = sums[gamma, i]
                                r[0] += TOP
                                r[1] += TOP
                                r[2] += m[i]
                                r[4] += m[i]
                                r[5] += TOP
                                r[6] += 1
            for gamma in GAMMAS:
                A = 1 + offer*sum(survival[1:gamma+1])
                for i, gib in enumerate(caches):
                    U, useful_U, M, _, useful_M, requests, output, overlap = sums[gamma, i]
                    base = sums[0, i][3]
                    if gamma == 0:
                        M = useful_M = base
                    yield dict(seed=seed, profile=profile, routing=mode, rounds=rounds,
                               gamma=gamma, frozen_cache_gib=gib, offer_p=offer if gamma else 0,
                               accept_first_given_offer=rates[0] if gamma else '',
                               all_accept_given_offer=survival[gamma] if gamma else '',
                               expected_output=A, sim_output=output/(rounds*LAYERS),
                               expected_accepted_draft=A-1,
                               accepted_draft_fraction=(A-1)/(offer*gamma) if gamma else '',
                               expected_target_rows=1+offer*gamma,
                               full_union=U/rounds, useful_union=useful_U/rounds,
                               dedup_fraction=1-U/requests,
                               first_pair_intersection=(overlap/(rounds*LAYERS)) if gamma == 1 else '',
                               baseline_miss_GB=base*BLOCK/rounds/1e9,
                               all_miss_GB_per_round=M*BLOCK/rounds/1e9,
                               useful_miss_GB_per_round=useful_M*BLOCK/rounds/1e9,
                               miss_GB_per_output=M*BLOCK/(rounds*A)/1e9,
                               io_amp=M/(base*A),
                               useful_fraction_of_misses=useful_M/M)


def prefetch_threshold(saved, wrong, overhead):
    return (wrong+overhead)/(saved+wrong) if saved+wrong else float('inf')


def prefetch_rows():
    for w in (0., .25, .5, 1.):
        for s in (.25, .5, 1.):
            for f in (0., .1, .25):
                t = prefetch_threshold(s, w, f)
                yield dict(saved_if_useful=s, cost_if_wrong=w, fixed_per_issue=f,
                           timely_precision_strictly_above=t, possible=t < 1.)


def write_csv(path, rows):
    seq = iter(rows)
    first = next(seq)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, first)
        w.writeheader()
        w.writerow(first)
        w.writerows(seq)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--quick', action='store_true', help='one shortened seed for smoke runs')
    parser.add_argument('--out', default=Path(__file__).parent, type=Path)
    cfg = parser.parse_args()
    if cfg.self_test:
        self_test()
        return
    start, cpu = perf_counter(), process_time()
    seeds = (41,) if cfg.quick else (41, 173)
    tokens, spec_n = (64, 16) if cfg.quick else (384, 128)
    cfg.out.mkdir(parents=True, exist_ok=True)
    sets = {
        'cache_sweep.csv': (r for seed in seeds for r in cache_rows(seed, tokens)),
        'warmup_pollution.csv': (r for seed in seeds for r in warm_rows(seed)),
        'rank_truncation.csv': (r for seed in seeds for r in rank_rows(seed, tokens)),
        'spec_union.csv': (r for seed in seeds for r in spec_rows(seed, spec_n)),
        'prefetch_threshold.csv': prefetch_rows(),
    }
    for name, rows in sets.items():
        write_csv(cfg.out/name, rows)
        print(f'{name} written', flush=True)
    print(f'wall_s={perf_counter()-start:.2f} cpu_s={process_time()-cpu:.2f}', flush=True)


if __name__ == '__main__':
    main()
