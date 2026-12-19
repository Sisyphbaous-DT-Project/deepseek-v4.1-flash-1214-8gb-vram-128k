"""Offline finite enumeration: single-round costs and exact sampling witnesses."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from itertools import product
import json
from math import isclose
from pathlib import Path
from runpy import run_path

W5 = run_path(str(Path(__file__).resolve().parents[2] / 'wave-05' / 'spec' / 'sim.py'))
N, RATES, BLOCK = (W5[k] for k in ('N', 'RATES', 'COLD_STEP'))
Model, group, group_cost = (W5[k] for k in ('Model', 'group', 'group_cost'))
LOOKUP_S, RING_S = .002, .006
BASE = Model()


@dataclass(frozen=True)
class Task:
    name: str
    match: int = 0
    offer: int = 0
    agree_after_df2: bool = False
    df2_score: float = .93
    lookup_rates: tuple = ((), ())
    lookup_routes: tuple = (0, 1)


TASKS = (
    Task('open_miss', df2_score=.80),
    Task('copy_hot', 30, 5, True, .89,
         ((.88, .99, .98, .98, .97), (.88, .98, .97, .96, .95)), (0, 0)),
    Task('edit_mixed', 13, 4, True, .84,
         ((.88, .96, .86, .78), (.88, .50, .27, .18))),
    Task('long_false_match', 28, 5, True, .90,
         ((.88, .20, .17, .12, .10), (.88, .15, .12, .10, .08)), (1, 1)),
    Task('retrieval_disagree', 17, 5, False, .93,
         ((.10, .97, .96, .95, .94), (.10, .35, .30, .25, .20))),
    Task('copy_cold_union', 28, 5, True, .89,
         ((.88, .99, .98, .98, .97), (.88, .98, .97, .96, .95)), (1, 1)),
)


@dataclass(frozen=True)
class Plan:
    source: str
    k: int
    ends: tuple
    signal: bool = False
    probe_lookup: bool = False
    run_df2: bool = False
    keep_ring: bool = False
    pretest: bool = True


def fixed(s, d, probe=False, made=None, ring=None):
    return Plan(s, d, (d,), False, probe, s == 'D' if made is None else made,
                s == 'L' if ring is None else ring)


def fail_atoms(rates):
    survive = 1.
    for j, a in enumerate(rates):
        yield j, survive*(1-a)
        survive *= a
    yield len(rates), survive


def add(result, prob, elapsed, **counts):
    for name, val in dict(seconds=elapsed, **counts).items():
        result[name] += prob*val


def finish(expected, atoms):
    assert isclose(sum(atoms.values()), 1.)
    total = 0.
    for t, mass in sorted(atoms.items()):
        total += mass
        if total >= .95 - 1e-12:
            expected['p95_s'] = t
            break
    expected['tps'] = expected['tokens']/expected['seconds']
    expected['GB_per_token'] = expected['GB']/expected['tokens']
    return dict(expected)


def evaluate(task, plan, m):
    exp, atoms = defaultdict(float), defaultdict(float)
    s, k = plan.source, plan.k
    assert 0 <= k <= min(plan.ends) <= max(plan.ends) <= (task.offer if s == 'L' else N)
    for kind, prior in enumerate((m.prior_cheap, 1-m.prior_cheap)):
        route = task.lookup_routes[kind] if s == 'L' else kind
        rates = task.lookup_rates[kind] if s == 'L' else RATES[kind]
        first = group(route, 0, k, m.pin_divisor)
        for j, fj in fail_atoms(rates):
            signals = ((kind, m.signal_accuracy), (1-kind, 1-m.signal_accuracy)) if plan.signal else ((0, 1.),)
            for signal, obs in signals:
                prob = prior*fj*obs
                if prob == 0:
                    continue
                end = plan.ends[signal] if j >= k else k
                stage = end > k and (j > k or not plan.pretest)
                done = end if stage else k
                waste = max(0, done-j)
                rollback = m.rollback_fixed_s + m.rollback_row_s*waste if waste else 0.
                cost = (m.loop_s + plan.run_df2*m.draft_setup_s + plan.probe_lookup*LOOKUP_S
                        + plan.keep_ring*RING_S + group_cost(first, m) + k*m.row_s + rollback
                        + (m.observer_s if j >= k and plan.signal else 0.))
                second = (0, 0, 0)
                if stage:
                    second = group(route, k+1, end, m.pin_divisor)
                    cost += group_cost(second, m) + m.wg_s + (end-k)*m.row_s
                atoms[cost] += prob
                add(exp, prob, cost, tokens=1+min(done, j), GB=(first[0]+second[0])*BLOCK,
                    cpu_group_keys=first[1]+second[1], cpu_full_calls=first[2]+second[2],
                    wasted_rows=waste, rollback_s=rollback, second_group=stage,
                    df2_calls=plan.run_df2, lookup_round=s == 'L')
    return dict(plan=asdict(plan), **finish(exp, atoms)), atoms


def plans(s, cap, probe):
    for d in range(1, cap+1):
        yield fixed(s, d, probe)
    for k in range(cap):
        for d in range(k+1, cap+1):
            yield Plan(s, k, (d,), False, probe, s == 'D', s == 'L')
        if k > 0:
            for ends in product(range(k, cap+1), repeat=2):
                if max(ends) > k:
                    yield Plan(s, k, ends, True, probe, s == 'D', s == 'L')


def best(task, m, candidates, p95=float('inf')):
    return max((r for p in candidates if (r := evaluate(task, p, m))[0]['p95_s'] <= p95),
               key=lambda r: r[0]['tps'])


def legacy(task, m, skip_min, warm):
    # Source-anchored frozen policy; the historic EMA phases and graph availability are not replayable.
    d = sum(task.df2_score**i >= .55 for i in range(1, N+1))
    if warm:
        trained = [evaluate(task, fixed('D', i), m)[0] for i in range(N+1)]
        cost = [a['seconds'] for a in trained]
        d_tokens = [a['tokens'] for a in trained]
    else:
        cost = (1., 1.35, 1.7, 2.05, 2.45, 2.85)
        d_tokens = [1+.7*i for i in range(N+1)]
    q = (.75, .88, .93, .96)[sum(task.match >= b for b in (6, 12, 24))]

    def choose(ref):
        if not task.offer:
            return 0
        gains = [(sum(q**i for i in range(z+1))/cost[z], z) for z in range(1,task.offer+1)]
        score, z = max(gains, key=lambda g: g[0])
        return z if score > 1.03*d_tokens[ref]/cost[ref] else 0

    if skip_min and task.offer and task.match >= skip_min and (l := choose(N)):
        return fixed('L', l, True, False)
    if task.agree_after_df2 and (l := choose(d)):
        return fixed('L', l, True, True)
    return fixed('D', d, True, True)


def run_suite(m, p95=float('inf')):
    no = fixed('T', 0)
    names = ('target', 'legacy_no_skip', 'legacy_skip8', 'legacy_warm_skip8', 'df2_fixed',
             'wave05_df2', 'dual_fixed', 'fusion')
    summary = {name: defaultdict(float) for name in names}
    all_atoms = {name: defaultdict(float) for name in names}
    cases = {}
    for task in TASKS:
        d = list(plans('D', N, False))
        dp = [replace(p, probe_lookup=True) for p in d]
        l = list(plans('L', task.offer, True))
        np = replace(no, probe_lookup=True)
        results = (
            evaluate(task, no, m), evaluate(task, legacy(task, m, 0, False), m),
            evaluate(task, legacy(task, m, 8, False), m), evaluate(task, legacy(task, m, 8, True), m),
            best(task, m, [no]+[p for p in d if max(p.ends) == p.k], p95),
            best(task, m, [no]+d, p95),
            best(task, m, [no,np]+[p for p in d+dp+l if max(p.ends) == p.k], p95),
            best(task, m, [no,np]+d+dp+l, p95),
        )
        cases[task.name] = {}
        for name, (info, a) in zip(names, results):
            cases[task.name][name] = info
            for metric, value in info.items():
                if metric not in ('plan', 'p95_s', 'tps', 'GB_per_token'):
                    summary[name][metric] += value/len(TASKS)
            for t, mass in a.items():
                all_atoms[name][t] += mass/len(TASKS)
    return dict(cases=cases, mixture={name: finish(summary[name], all_atoms[name]) for name in names})


def wave05_parity():
    originals = W5['round_rate']()['optima']
    t = TASKS[0]
    out = {}
    for name in ('fixed', 'split_no_pretest', 'none', 'signal'):
        o = originals[name]
        k = o['k']
        now, _ = evaluate(t, Plan('D', k, tuple(o['endpoints']), o['mode'] == 'signal',
                                  False, True, False, o['pretest']), BASE)
        for key in ('tokens', 'seconds', 'GB', 'tps', 'p95_s', 'cpu_full_calls'):
            assert isclose(now[key], o[key], rel_tol=1e-12), (name, key, now[key], o[key])
        out[name] = now
    return out


def witnesses():
    atom = W5['atom']
    p = (F(1, 2), F(1, 2))
    g = (F(1), F(0))
    delta = (F(1), F(0))
    a, r = atom(p, delta, (F(1), F(1)), 'standard')
    assert a == (F(1, 2), F(0)) and r == (F(0), F(1, 2))
    data = {}
    for proposal in ('naive', 'conditional', 'unified', 'match'):
        a, r = atom(p, p, g, proposal)
        data[proposal] = dict(P_A=str(a[0]+r[0]), retained=str(sum(a)))
    assert data['naive']['P_A'] == '3/4'
    assert all(data[k]['P_A'] == '1/2' for k in ('conditional', 'unified', 'match'))
    # Equality is an admission signal only after the deterministic neural draft is made.
    for t in TASKS:
        for k, rs in enumerate(t.lookup_rates):
            if rs:
                assert len(rs) == t.offer
                assert rs[0] == RATES[k][0] if t.agree_after_df2 else rs[0]+RATES[k][0] <= 1
    return dict(deterministic_lookup=dict(P_A='1/2', retained='1/2'), post_draw_gate=data,
                wave05_joint_and_sequence=W5['distribution_witness'](),
                rollback=W5['rollback_witness']())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    normal = run_suite(BASE)
    sens = {label: run_suite(model, cap)['mixture'] for label, model, cap in (
        ('no_retention', replace(BASE, pin_divisor=0), float('inf')),
        ('beta_2.28', replace(BASE, beta=2.28), float('inf')),
        ('cpu_call_x3', replace(BASE, cpu_full_call_s=BASE.cpu_full_call_s*3), float('inf')),
        ('p95_1.2_per_task', BASE, 1.2),
        ('uninformative_signal', replace(BASE, signal_accuracy=.5), float('inf')),
    )}
    b = normal['mixture']
    assert b['fusion']['tps'] >= b['dual_fixed']['tps'] and b['fusion']['tps'] > b['wave05_df2']['tps']
    assert normal['cases']['copy_hot']['fusion']['plan']['source'] == 'L'
    assert normal['cases']['copy_cold_union']['fusion']['plan']['source'] == 'D'
    res = dict(base=asdict(BASE), GB_per_key=BLOCK, lookup_s=LOOKUP_S, ring_s=RING_S,
               common_depth=N, task_weight=1/len(TASKS), tasks=[asdict(t) for t in TASKS],
               source_routes=W5['round_rate']()['route_stats'], wave05_parity=wave05_parity(),
               default=normal, sensitivities=sens, sampling=witnesses())
    raw = (json.dumps(res, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    out = Path(__file__).with_name('results.json')
    if args.check:
        assert out.read_bytes() == raw, 'results.json differs'
        print('OK: exact witnesses, wave-05 parity and byte-for-byte reproduction')
    else:
        out.write_bytes(raw)
    for name, a in b.items():
        print(f'{name:22s} {a["tps"]:.6f} tok/s   {a["GB_per_token"]:.6f} GB/tok   P95 {a["p95_s"]:.6f} s')


if __name__ == '__main__':
    main()
