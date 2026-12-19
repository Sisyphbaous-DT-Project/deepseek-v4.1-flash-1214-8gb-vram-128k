"""Finite-state arithmetic only; no model, device, timer or network dependency."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from math import isclose
from pathlib import Path


N = 5
RATES = ((.88, .93, .91, .86, .76), (.88, .46, .32, .25, .20))
COLD_STEP = 1.80044 * 1.002 / 240


def scaled(p, a):
    return tuple(a * v for v in p)


def minus(p, a):
    return tuple(v - w for v, w in zip(p, a))


def overlap(p, q):
    return tuple(min(v, w) for v, w in zip(p, q))


def atom(p, q, g, mode):
    m = tuple(v * w for v, w in zip(q, g))
    z = sum(m)
    if mode == 'unified':
        kept = overlap(p, m)
        corrected = minus(p, kept)
    elif mode == 'conditional':
        kept = overlap(scaled(p, z), m)
        corrected = minus(p, kept)
    elif mode == 'match':
        kept = tuple(v * w for v, w in zip(p, m))
        corrected = minus(p, kept)
    elif mode == 'standard':
        kept = overlap(p, q)
        corrected = minus(p, kept)
    else:
        kept = tuple(v * w for v, w in zip(overlap(p, q), g))
        prior = minus(p, overlap(p, q))
        reject = z - sum(kept)
        residual = scaled(prior, reject / sum(prior)) if reject else (F(0),) * len(p)
        corrected = tuple(v + w for v, w in zip(scaled(p, 1-z), residual))
    assert sum(kept) + sum(corrected) == 1
    return kept, corrected


def walk(kernel, length):
    leaves = {(): F(1)}
    for _ in range(length):
        leaves = {h+(x,): mass*prob for h, mass in leaves.items()
                  for x, prob in enumerate(kernel(h))}
    return leaves


def tv(a, b):
    return sum(abs(a.get(h, 0) - b.get(h, 0)) for h in a.keys() | b.keys()) / 2


def distribution_witness():
    u = (F(1, 2), F(1, 2))
    modes = ('naive', 'standard', 'conditional', 'unified', 'match')
    gate = (F(1), F(0))
    tiny = {}
    for mode in modes:
        a, b = atom(u, u, gate, mode)
        tiny[mode] = dict(A=str(a[0]+b[0]), retained=str(sum(a)))
    assert tiny['naive']['A'] == '3/4'
    assert tiny['unified']['retained'] == '1/2' and tiny['conditional']['retained'] == '1/4'

    def ref(h):
        a = F(2 + (len(h) % 3) + (h[-1] if h else 0), 7)
        return a, 1-a

    def law(h, mode):
        p = ref(h)
        a = F(5 - ((sum(h) + len(h)) % 4), 7)
        q = (a, 1-a)
        g = (F(1), F(1, 3)) if sum(h) % 2 == 0 else (F(0), F(2, 3))
        keep, rest = atom(p, q, g, mode)
        return tuple(v + w for v, w in zip(keep, rest))

    truth = walk(ref, 6)
    errors = {m: str(tv(truth, walk(lambda h: law(h, m), 6))) for m in modes}
    assert all(errors[m] == '0' for m in modes[1:]) and errors['naive'] != '0'
    after = defaultdict(F)
    oracle = defaultdict(F)
    causal = defaultdict(F)
    for x1, x2, fresh in product(range(2), repeat=3):
        oracle[x1, fresh] += F(1, 8)
        after[x1, x2 if x2 == 0 else fresh] += F(1, 8)
        causal[x1, x2 if x1 == 0 else fresh] += F(1, 8)
    assert tv(oracle, after) == F(1, 4) and tv(oracle, causal) == 0
    trans = lambda d: {''.join('AB'[x] for x in k): str(v) for k, v in sorted(d.items())}
    return dict(binary=tiny, markov_6_token_TV=errors, two_token_joint=dict(
        target=trans(oracle), look_at_X2_then_replace=trans(after), causal_gate=trans(causal)))


@lru_cache(None)
def routes(kind):
    rows = [set() for _ in range(N+1)]
    hot, cpu = set(), set()
    for layer in range(40):
        nhot = 1 + layer % 2
        cold = list(range(10, 16-nhot))
        for t in range(nhot):
            hot.add((layer, t))
        if layer % 2 == 0:
            cpu.add((layer, 0))
        for j in range(N+1):
            if j == 0:
                ext = []
            elif j == 1:
                ext = [30] if layer % 2 == 0 else []
            elif kind == 0:
                ext = [30] if layer % 2 == 0 else []
                if layer % 4 == 0:
                    ext += [40 + j // 2]
            else:
                ext = [60 + 10*j + t for t in range(4)]
            ids = list(range(nhot)) + cold[:len(cold)-len(ext)] + ext
            assert len(set(ids)) == 6
            rows[j].update((layer, i) for i in ids)
    return tuple(map(frozenset, rows)), frozenset(hot), frozenset(cpu)


@dataclass(frozen=True)
class Model:
    beta: float = 2.85
    prior_cheap: float = .48
    signal_accuracy: float = .87
    observer_s: float = .008
    loop_s: float = .196
    draft_setup_s: float = .050
    wg_s: float = .018
    row_s: float = .028
    cpu_group_s: float = .00020
    cpu_full_call_s: float = .00130
    rollback_fixed_s: float = .012
    rollback_row_s: float = .009
    pin_divisor: int = 1


@lru_cache(None)
def group(kind, first, last, pin_divisor):
    rows, hot, cpu = routes(kind)
    resident = set(hot)
    if first and pin_divisor:
        resident.update(key for key in set.union(*(set(v) for v in rows[:first]))
                        if (key[0]+key[1]) % pin_divisor == 0)
    union = set().union(*rows[first:last+1])
    return (len(union-resident), len(union & cpu),
            sum(len(row & cpu) for row in rows[first:last+1]))


@lru_cache(None)
def first_failure(kind):
    mass = 1.0
    outcomes = []
    for j, a in enumerate(RATES[kind]):
        outcomes.append((j, mass*(1-a)))
        mass *= a
    outcomes.append((N, mass))
    assert isclose(sum(w for _, w in outcomes), 1)
    return tuple(outcomes)


def group_cost(g, model):
    disk, cpu_keys, cpu_calls = g
    return disk*COLD_STEP/model.beta + cpu_keys*model.cpu_group_s + cpu_calls*model.cpu_full_call_s


def evaluate(model, k, depths, mode, pretest=True):
    expected = defaultdict(float)
    time_atoms = defaultdict(float)
    for kind in range(2):
        wt = model.prior_cheap if kind == 0 else 1-model.prior_cheap
        accuracy = 1.0 if mode == 'oracle' else model.signal_accuracy
        signals = ((0, 1.0),) if mode == 'none' else ((kind, accuracy), (1-kind, 1-accuracy))
        first = group(kind, 0, k, model.pin_divisor)
        for j, fail_prob in first_failure(kind):
            for signal, rate in signals:
                prob = wt * fail_prob * rate
                if not prob:
                    continue
                end = depths[signal] if j >= k else k
                attempt = end > k
                stage = attempt and (j > k or not pretest)
                reach = end if stage else k
                emitted = 1 + min(reach, j)
                discarded = max(0, reach-j)
                r = (model.rollback_fixed_s + model.rollback_row_s*discarded) if discarded else 0.0
                probe = model.observer_s if j >= k and mode == 'signal' else 0.0
                second = group(kind, k+1, end, model.pin_divisor) if stage else (0, 0, 0)
                g = tuple(a+b for a, b in zip(first, second))
                cost = (model.loop_s + model.draft_setup_s*bool(k or attempt) + probe
                        + group_cost(first, model) + k*model.row_s + r)
                if stage:
                    cost += group_cost(second, model) + model.wg_s + (end-k)*model.row_s
                time_atoms[cost] += prob
                for key, value in dict(tokens=emitted, seconds=cost, GB=g[0]*COLD_STEP,
                                       cpu_group_keys=g[1], cpu_full_calls=g[2],
                                       discarded_rows=discarded, rollback_s=r,
                                       stage_launch=stage, second_attempt=attempt,
                                       signal_s=probe).items():
                    expected[key] += prob*value
    assert isclose(sum(time_atoms.values()), 1)
    acc = 0.0
    for t, prob in sorted(time_atoms.items()):
        acc += prob
        if acc >= .95 - 1e-12:
            expected['p95_s'] = t
            break
    return dict(k=k, endpoints=list(depths), mode=mode, pretest=pretest,
                tps=expected['tokens']/expected['seconds'], **expected)


def best(model, flavor, cap=1e9):
    fixed = [evaluate(model, k, (k,), 'none') for k in range(N+1)]
    candidates = fixed[:]
    if flavor != 'fixed':
        mode, pretest = ('none', False) if flavor == 'split_no_pretest' else (flavor, True)
        starts = range(0 if mode == 'none' else 1, N)
        width = 1 if mode == 'none' else 2
        for k in starts:
            for depths in product(range(k, N+1), repeat=width):
                if max(depths) > k:
                    candidates.append(evaluate(model, k, depths, mode, pretest))
    feasible = [v for v in candidates if v['p95_s'] <= cap]
    return max(feasible, key=lambda v: v['tps']) if feasible else dict(infeasible=True)


def switch(pred, lo, hi):
    assert pred(lo) != pred(hi)
    old = pred(lo)
    for _ in range(26):
        mid = (lo+hi)/2
        if pred(mid) == old:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def round_rate():
    fields = ('fixed', 'split_no_pretest', 'none', 'signal', 'oracle')
    base = Model()
    bests = {f: best(base, f) for f in fields}
    assert bests['oracle']['tps'] >= bests['signal']['tps'] > bests['none']['tps']
    assert bests['none']['tps'] >= bests['split_no_pretest']['tps'] >= bests['fixed']['tps']
    assert all(group(t, 0, 0, 1) == (180, 20, 20) for t in range(2))
    assert all(group(t, 0, N, 1)[2] == 120 for t in range(2))
    compare = lambda a, b: a['tps'] > b['tps'] + 1e-10
    beats = lambda m: compare(best(m, 'signal'), best(m, 'none'))
    minimum_signal_accuracy = switch(lambda x: beats(replace(base, signal_accuracy=x)), .5, 1.)
    max_observer_s = switch(lambda x: beats(replace(base, observer_s=x)), 0., .6)
    sample = evaluate(base, 1, (5, 1), 'signal')
    no_test = evaluate(base, 1, (5, 1), 'signal', False)
    assert isclose(sample['tokens'], no_test['tokens']) and sample['seconds'] < no_test['seconds']
    depth_stats = {str(kind): [dict(last=d, cold_keys=group(kind,0,d,1)[0],
                                    cpu_calls=group(kind,0,d,1)[2],
                                    survival=sum(p for j,p in first_failure(kind) if j>=d))
                               for d in range(N+1)] for kind in range(2)}
    return dict(model=asdict(base), rates=RATES, GB_per_cold_key=COLD_STEP,
                route_stats=depth_stats, optima=bests, fixed_depths=[evaluate(base, k, (k,), 'none') for k in range(N+1)],
                switches=dict(min_signal_accuracy_to_beat_best_blind=minimum_signal_accuracy,
                              max_observer_s_to_beat_best_blind=max_observer_s),
                pretest_pair=dict(on=sample, off=no_test),
                sensitivity={name: {f: best(m, f, cap) for f in ('fixed', 'none', 'signal', 'oracle')}
                    for name, m, cap in [('beta_2.28', replace(base, beta=2.28), 1e9),
                        ('cpu_call_x3', replace(base, cpu_full_call_s=base.cpu_full_call_s*3), 1e9),
                        ('no_retention', replace(base, pin_divisor=0), 1e9),
                        ('p95_le_1.2s', base, 1.2)]})


def ordering_witness():
    x, start, y = .100, .040, .200
    h, w = x-start, start+y-x
    threshold = w/(w+h)
    samples = []
    for s in (.25, threshold, .9):
        stop_first = x+s*y
        early = max(x, start+y)
        assert isclose(early, x+s*(y-h)+(1-s)*w)
        samples.append(dict(survival=s, prefix_first_s=stop_first, early_s=early,
                            suffix_job_fraction_prefix_first=s, suffix_job_fraction_early=1))
    assert samples[0]['prefix_first_s'] < samples[0]['early_s']
    assert samples[-1]['prefix_first_s'] > samples[-1]['early_s']
    return dict(prefix_ready_s=x, scheduled_early_start_s=start, job_s=y,
                early_saved_if_live_s=h, early_unrecoverable_if_dead_s=w,
                threshold=threshold, examples=samples)


def rollback_witness():
    def advance(state, x):
        ring, i, acc = state
        ring = list(ring)
        ring[i % 2] = x
        return tuple(ring), i+1, acc+x

    before = ((1, 2), 2, 3)
    committed = advance(before, 3)
    tentative = advance(advance(committed, 9), 8)
    logical_only = (tentative[0], committed[1], tentative[2])
    # Each continued state gives a synthetic, normalized binary target law.
    next_A = lambda s: F(sum(s[0]) + s[2], 64)
    assert next_A(committed) == F(11, 64) and next_A(logical_only) == F(5, 8)
    return dict(before=before, committed=committed, scratch=tentative,
                length_only=logical_only, next_A_restored=str(next_A(committed)),
                next_A_length_only=str(next_A(logical_only)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    res = dict(distribution=distribution_witness(), cost=round_rate(),
               verification_order=ordering_witness(), rollback=rollback_witness())
    raw = (json.dumps(res, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    filename = Path(__file__).with_name('results.json')
    if args.check:
        assert raw == filename.read_bytes(), 'saved JSON differs'
        print('OK: finite-space assertions and byte-for-byte JSON reproduction')
    else:
        filename.write_bytes(raw)
    for label, info in res['cost']['optima'].items():
        print(f'{label:17s} {info["k"]} -> {info["endpoints"]}  {info["tps"]:.6f} tok/s')
