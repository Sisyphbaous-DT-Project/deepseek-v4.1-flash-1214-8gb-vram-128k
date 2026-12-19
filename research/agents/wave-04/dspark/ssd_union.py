"""小型合成验证：仅标准库，读取已有 profile，输出本目录 JSON。"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parents[2] / 'simulations' / 'profile.json'
D0 = 1.80044  # 十进制 GB，题设四舍五入值
N = 5
C0, C_BATCH, C_ROW = 0.196, 0.070, 0.028
SCHED, LIMIT, GUARD = 0.002, 1.35, 0.02
SEED, TRIALS = 121403, 30000


def lane(add, conf, offset=0, shape='nested', true=None, actual_add=None):
    return dict(add=add, conf=conf, offset=offset, shape=shape,
                true=conf if true is None else true,
                actual_add=add if actual_add is None else actual_add)


LOCAL = [.92, .89, .80, .60, .35]
CASES = {
    'local_overlap': [lane([1, 1, 1, 2, 3], LOCAL)],
    'disjoint_low': [lane([4] * N, [.65, .58, .45, .35, .25], shape='disjoint')],
    'nonunimodal': [lane([4] * N, [.65, .95, .95, .95, .95])],
    'confidence_trap_batch': [lane([4] * N, [.97, .96, .92, .88, .8], shape='disjoint'),
                              lane([0, 0, 1, 1, 1], [.78, .76, .7, .58, .4])],
    'confidence_shift': [lane([1, 1, 1, 2, 3], LOCAL, true=[.14, .45, .30, .25, .20])],
    'union_shift': [lane([0, 0, 0, 0, 0], LOCAL, actual_add=[4] * N, shape='disjoint')],
}


def routes(spec, p, actual):
    offsets = spec['actual_add' if actual else 'add']
    rows = [set() for _ in range(N + 1)]
    for layer in range(p['layers']):
        hot = 1 + layer % 2
        rotate = (layer * 7 + spec['offset']) % 96
        hot_ids = [(j + rotate) % 96 for j in range(hot)]
        cold = [96 + (rotate + j) % 288 for j in range(p['topk'] - hot)]
        for j, extra in enumerate([0, *offsets]):
            shift = (j - 1) * 12 if spec['shape'] == 'disjoint' else 0
            support = cold[:len(cold) - extra] + [96 + (rotate + 100 + shift + t) % 288 for t in range(extra)]
            rows[j].update(layer * p['experts'] + expert for expert in hot_ids + support)
    assert all(len(row) == p['layers'] * p['topk'] for row in rows)
    return rows


def survival(rates):
    return list(itertools.accumulate(rates, lambda a, b: a * b))


def evaluate(depths, specs, rows, p, bw, *, actual=False, sched=0.0):
    scheduled = [row for r, k in enumerate(depths) for row in rows[r][:k+1]]
    union = set().union(*scheduled)
    miss = sum(e % p['experts'] >= 96 for e in union)
    gb = D0 * miss / (p['layers'] * p['topk']) * p['amp']
    forward = gb / bw + C0 + C_BATCH * (len(depths) - 1) + C_ROW * sum(depths)
    t = forward + (p['draft_s'] if any(depths) else 0.0) + sched
    outputs = [1 + sum(survival(s['true' if actual else 'conf'])[:k])
               for k, s in zip(depths, specs)]
    return dict(depth=list(depths), rows=len(scheduled), union_keys=len(union), miss_keys=miss,
                physical_GB=gb, cycle_s=t, expected_by_stream=outputs,
                tps_by_stream=[v / t for v in outputs], batch_tps=sum(outputs) / t, within_cap=t <= LIMIT)


def select(specs, rows, p, bw, sched):
    baseline = evaluate([0] * len(specs), specs, rows, p, bw)
    options = (evaluate(d, specs, rows, p, bw, sched=sched)
               for d in itertools.product(range(N + 1), repeat=len(specs)))
    feasible = [x for x in options if x['within_cap'] and any(x['depth'])]
    best = max(feasible, key=lambda x: (x['batch_tps'], -x['rows'], x['depth']), default=baseline)
    if best['batch_tps'] <= (1 + GUARD) * baseline['batch_tps']:
        return evaluate(baseline['depth'], specs, rows, p, bw, sched=sched)
    return best


def confidence_top_k(specs, budget):
    ranked = sorted((-s, r, j) for r, spec in enumerate(specs)
                    for j, s in enumerate(survival(spec['conf'])))
    return [sum(r == req for _, r, _ in ranked[:budget]) for req in range(len(specs))]


def acceptance_samples(specs, seed):
    rng = random.Random(seed)
    sums = [[0] * (N + 1) for _ in specs]
    for _ in range(TRIALS):
        for r, s in enumerate(specs):
            count = 0
            for probability in s['true']:
                if rng.random() >= probability:
                    break
                count += 1
            for k in range(N + 1):
                sums[r][k] += 1 + min(k, count)
    return [[v / TRIALS for v in counts] for counts in sums]


def selection_bias_toy():
    tokens = ('A', 'B')
    # Exact enumeration: p=q=uniform; admitted drafts always accepted.
    pairs = tuple(itertools.product(tokens, repeat=2))
    p = lambda fn: sum(fn(draft, fresh) == 'A' for draft, fresh in pairs) / len(pairs)
    target = p(lambda _, fresh: fresh)
    fixed = p(lambda draft, _: draft)
    leaking = p(lambda draft, fresh: draft if draft == 'A' else fresh)
    assert (target, fixed, leaking) == (.5, .5, .75)
    return dict(target_A=target, fixed_depth_A=fixed, token_dependent_depth_A=leaking)


def run():
    raw = PROFILE.read_bytes()
    p = json.loads(raw)
    assert (p['layers'], p['experts'], p['topk']) == (40, 384, 6)
    assert p['ssd_random'] == 2.85 and p['spec_len'] == 0
    result = dict(profile_sha256=hashlib.sha256(raw).hexdigest(),
                  profile_selected={k: p[k] for k in ('layers', 'experts', 'topk', 'ssd_random', 'sustained', 'qd', 'amp', 'ram_cache', 'cache_eff', 'overlap', 'spec_len', 'accept', 'spec_union', 'draft_s')},
                  params=dict(D0_GB=D0, hit_at_depth0=.25, depth_max=N, c0_s=C0,
                              c_extra_stream_s=C_BATCH, c_extra_row_s=C_ROW, sched_s=SCHED,
                              round_cap_s=LIMIT, relative_gain_floor=GUARD, seed=SEED, trials=TRIALS),
                  cases={}, selection_bias_toy=selection_bias_toy())
    for idx, (name, specs) in enumerate(CASES.items()):
        nominal = [routes(s, p, False) for s in specs]
        actual = [routes(s, p, True) for s in specs]
        samples = acceptance_samples(specs, SEED + idx)
        result['cases'][name] = dict(inputs=specs, empirical_outputs_by_depth=samples, bandwidth={})
        for r, s in enumerate(specs):
            for d, expected in enumerate([1 + sum(survival(s['true'])[:k]) for k in range(N + 1)]):
                assert abs(samples[r][d] - expected) < .035, (name, r, d)
        for regime, factor in [('short', 1), ('sustained', p['sustained'])]:
            bw = factor * p['ssd_random']
            best = select(specs, nominal, p, bw, SCHED)
            oracle = select(specs, actual, p, bw, SCHED) if all(s['true'] == s['conf'] for s in specs) else select(
                [s | {'conf': s['true']} for s in specs], actual, p, bw, SCHED)
            policies = {f'fixed{d}': ([d] * len(specs), 0.0) for d in (0, 1, 3, 5)}
            policies['confidence_same_rows'] = (confidence_top_k(specs, sum(best['depth'])), SCHED)
            policies['ssd_union'] = (best['depth'], SCHED)
            policies['oracle'] = (oracle['depth'], SCHED)
            entries = {}
            for policy, (deps, sched) in policies.items():
                pred = evaluate(deps, specs, nominal, p, bw, sched=sched)
                observed = evaluate(deps, specs, actual, p, bw, actual=True, sched=sched)
                observed['mc_batch_tps'] = sum(samples[r][k] for r, k in enumerate(deps)) / observed['cycle_s']
                entries[policy] = dict(predicted=pred, synthetic_truth=observed)
            out = result['cases'][name]['bandwidth'][regime] = dict(beta_GBs=bw, policies=entries)
            if len(specs) == 1:
                out['dynamic_scan'] = [evaluate([d], specs, nominal, p, bw, sched=SCHED) for d in range(N + 1)]
            assert entries['fixed0']['synthetic_truth']['miss_keys'] == 180
            print(f'{name:24} {regime:9} ' + ' '.join(
                f'{label}:{e["synthetic_truth"]["depth"]}/{e["synthetic_truth"]["batch_tps"]:.3f}'+
                ('' if e['synthetic_truth']['within_cap'] else '*') for label, e in entries.items()))
    short = lambda n: result['cases'][n]['bandwidth']['short']['policies']
    truth = lambda entries, name: entries[name]['synthetic_truth']
    x = short('nonunimodal')
    assert truth(x, 'fixed1')['batch_tps'] < truth(x, 'fixed0')['batch_tps'] < truth(x, 'ssd_union')['batch_tps']
    x = short('confidence_trap_batch')
    assert truth(x, 'ssd_union')['rows'] == truth(x, 'confidence_same_rows')['rows']
    assert truth(x, 'ssd_union')['batch_tps'] > truth(x, 'confidence_same_rows')['batch_tps']
    x = short('confidence_shift')
    assert truth(x, 'ssd_union')['batch_tps'] < truth(x, 'fixed0')['batch_tps']
    x = short('union_shift')
    assert x['ssd_union']['predicted']['within_cap'] and not truth(x, 'ssd_union')['within_cap']
    return json.dumps(result, ensure_ascii=False, indent=2) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='复算并核对已保存的数据，不写文件')
    args = parser.parse_args()
    output = HERE / 'synthetic.json'
    data = run().encode('utf-8')
    if args.check:
        assert data == output.read_bytes(), '重新生成的 JSON 与已保存数据不一致'
        print('OK: assertions and byte-for-byte JSON reproduction')
    else:
        output.write_bytes(data)
