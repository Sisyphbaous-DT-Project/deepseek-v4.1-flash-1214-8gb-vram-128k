"""Deterministic scalar comparisons with archived shape/rate metadata; time in microseconds."""
import argparse
import json
import math
import random
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULT = HERE / 'results.json'


def previous(m, w, a, b):
    t = (6 - m) * (a + b)
    for j in range(1, m):
        t = max(t, j * w) + a + b
    return t


def cpu_tail(m, ra, rb, a, b, da=0, db=0, issue=0):
    if not m:
        return 6 * (a + b), 6 * (a + b)
    w = ra + rb
    t = previous(m, w, a, b)
    whole = max(t, m * w) + a + b
    fa = max(t, m * w - rb + da) + a
    split = max(fa, m * w + da + db) + b + issue
    return whole, split


def decode_case(m, ra, rb, a, b, down_bytes, hidden, ff, width=1,
                pcie_gbs=12.868, pcie_lag_us=0, gpu_lag_us=0,
                da=12, db=12, issue=40):
    w = ra + rb
    t = previous(m, w, a, b)
    r = m * w
    p_free, g_free = r + pcie_lag_us, r + gpu_lag_us
    bw_us = 8 + down_bytes / (pcie_gbs * 1000)
    hx_us = 9 + width * ff * 4 / (pcie_gbs * 1000)
    join_us = 9 + width * hidden * 4 / (12.712 * 1000)
    g = 25
    times = {}
    trace = {}
    for name, r_a, r_b, e in [('whole', r, r, 0), ('last', r-rb+da, r+da+db, issue)]:
        fa = max(t, r_a) + a
        fw = max(r_b, p_free) + bw_us
        fhw = max(fa, fw) + hx_us
        s = max(fhw, g_free)
        times[name + '_cpu'] = max(fa, r_b) + b + e
        times[name + '_gpu_down'] = s + g + join_us + e
        trace[name] = dict(gu_finished=fa, gpu_weight_ready=fw, gpu_both_ready=fhw, gpu_start=s)
    return dict(m=m, R=r, F_prev=t, a=a, b=b, r_A=ra, r_B=rb, pcie_lag=pcie_lag_us,
                gpu_lag=gpu_lag_us, da=da, db=db, issue=issue, h2d_weight=bw_us, h2d_h=hx_us,
                gpu_service=g, d2h_join=join_us, times_us=times, trace_us=trace,
                split_cpu_saving=times['whole_cpu']-times['last_cpu'],
                split_gpu_down_saving=times['whole_gpu_down']-times['last_gpu_down'],
                combo_vs_whole_cpu_saving=times['whole_cpu']-times['last_gpu_down'],
                interaction=times['whole_gpu_down']-times['last_gpu_down']-times['whole_cpu']+times['last_cpu'])


def params(layer, p, bw, eff):
    n = p['hidden'] * p['intermediate']
    rd = lambda r: layer[r] * 1.002 / (bw * 1000)
    cpu = lambda r: n / (p['cpu_dot'].get(layer[r+'_q'], p['cpu_dot']['other']) * eff * 1000)
    return rd('gate')+rd('up'), rd('down'), cpu('gate')+cpu('up'), cpu('down')


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-8), (x, y)


def check_existing(layouts, p):
    sys.path.insert(0, str(ROOT / 'theory'))
    from decode import cost
    n = 0
    for (tag, ls), bw, issue, mode in product(layouts.items(), (2.15, 2.85, 3.10), (0, 50, 200, 500), ('whole', 'last')):
        existing = cost(tag, 131072, bw, .79, issue, mode)
        ours = []
        for m in range(7):
            vals = [cpu_tail(m, *params(l, p, bw, .79), issue=issue) for l in ls]
            ours.append(sum(w if mode == 'whole' else min(w, lst) for w, lst in vals))
        for m in range(7):
            close(ours[m]-ours[0], (existing[m]-existing[0])*1e6)
            n += 1
    return n


def arithmetic():
    rng = random.Random(81523)
    for _ in range(256):
        c = [rng.randint(-127, 127) for _ in range(32)]
        ternary = [rng.randint(-1, 1) for _ in c]
        q4 = [rng.randrange(16) for _ in c]
        d_x = F(rng.randint(0, 8), 16)
        d_i = F(rng.randint(0, 8), 32) * rng.choice(range(1, 16, 2))
        eps = rng.choice((-1, 1))
        dw, mw = F(rng.randrange(10), 64), -F(rng.randrange(10), 32)
        iq1 = sum(d_x * a * d_i * (g + F(eps, 8)) for a,g in zip(c,ternary))
        close_iq1 = d_x*d_i/8 * sum(a*(8*g+eps) for a,g in zip(c,ternary))
        assert iq1 == close_iq1 == d_x*d_i*(sum(a*g for a,g in zip(c,ternary))+F(eps,8)*sum(c))
        qk = sum(d_x * a * (dw*q+mw) for a,q in zip(c,q4))
        assert qk == d_x*(dw*sum(a*q for a,q in zip(c,q4))+mw*sum(c))
    c = [3]*12+[-2]*8+[0]*12
    weights = list(range(16))*2
    s = sum(c)
    dot = sum(a*b for a,b in zip(c,weights))
    naive = F(1,8)*F(1,4)*dot
    qk = naive - F(1,8)*F(3,16)*s
    assert s == 20 and qk-naive == F(-15,32)
    assert round(F(1,2)) == 0 and round(F(1,2)+F(1,1024)) == 1
    return dict(groups_each=256, q4_k_correction_example=dict(sum_codes=s, dot_codes=dot, with_sum=str(qk), without_sum=str(naive), omitted_correct_minus_wrong=str(qk-naive)), iq1_dp4a_weight_bounds=[-9,9], signed_int8_sum_range_for_32=[-4096,4064], tie_example_codes=[0,1])


def tile_rows():
    results = []
    E, H, Ff, q = 4, 2048, 512, 8
    w = E*H*Ff*(2*136+144)//256
    for n, ready in product(range(1, 17), (0, 1200)):
        ref = max((w+10*Ff*E*n)/155000, E*H*Ff*3*n/100000) + 14
        fused = max((w+2.5*Ff*E*n)/155000, E*H*Ff*3*q*math.ceil(n/q)/250000) + 9
        results.append(dict(rows_per_expert=n, uniform_group=E, independent_path_us=ready, weights_B=w,
                            reference_gpu_us=ref, fused_gpu_us=fused, layer_saving_us=max(ready,ref)-max(ready,fused)))
    return results


def placement():
    C, g0, g1, tax = 550, 800, 360, 85
    f0, f1 = g0/(C+g0), g1/(C+g1)
    t = lambda g, f: max(C*f,g*(1-f))+tax
    affinities = []
    for g in (380, 800, 950):
        s0,s1,l0,l1 = 700,820,200,107
        old, new = max(s0,g)+l0, max(s1,g)+l1
        affinities.append(dict(gpu_path_us=g, prep_before=s0, prep_after=s1, extra_prep_on_path=max(s1,g)-max(s0,g), submit_saved=l0-l1, before_us=old, after_us=new, saving_us=old-new))
    return dict(cpu_all=C, gpu_all_ref=g0, gpu_all_fused=g1, share_tax=tax, f_old=f0, f_new=f1,
                ref_unshared=g0, ref_old_share=t(g0,f0), fused_unshared=g1, fused_old_share=t(g1,f0),
                fused_new_share=t(g1,f1), tax_limit_ref=g0*g0/(C+g0), tax_limit_fused=g1*g1/(C+g1),
                affinity_examples=affinities)


def generate():
    p = json.loads((ROOT/'simulations/profile.json').read_text(encoding='utf8'))
    layouts = {tag: json.loads((ROOT/f'data/{tag}-layout.json').read_text(encoding='utf8'))['layers'] for tag in ('u','m')}
    n = 0
    for m,ra,rb,a,b in product(range(1,7), range(1,7), range(1,7), range(1,7), range(1,7)):
        w, z = cpu_tail(m,ra,rb,a,b)
        assert w-z == max(0,min(a,rb,m*(ra+rb)-previous(m,ra+rb,a,b)))
        n += 1
    representative = layouts['u'][0]
    rows = []
    for eff, bw, m, lag in product((.64,.79,1.05), (2.15,2.85,3.10), range(1,7), (0,120,400,900)):
        row = decode_case(m, *params(representative,p,bw,eff), representative['down'], p['hidden'], p['intermediate'], pcie_lag_us=lag)
        row.update(eff=eff, bw=bw, layer=representative['layer'])
        assert min(row['times_us'].values()) >= row['R']
        rows.append(row)
    thresholds = []
    for (tag, ls), bw, eff, m in product(layouts.items(), (2.15,2.85,3.10), (.64,.79,1.05), range(1,7)):
        cap, cap_paid = [], []
        for layer in ls:
            inputs = params(layer,p,bw,eff)
            w, s = cpu_tail(m, *inputs)
            _, paid = cpu_tail(m, *inputs, da=12, db=12)
            cap.append(w-s)
            cap_paid.append(w-paid)
        thresholds.append(dict(layout=tag,bw=bw,eff=eff,m=m, ideal_issue_min_us=min(cap),ideal_issue_max_us=max(cap),
                               spent_disk_issue_min_us=min(cap_paid),spent_disk_issue_max_us=max(cap_paid),
                               layers_with_40us_win=sum(x>40 for x in cap_paid)))
    key = decode_case(3,*params(representative,p,2.85,.79),representative['down'],p['hidden'],p['intermediate'])
    total = key['h2d_weight']+key['h2d_h']+key['gpu_service']+key['d2h_join']+key['issue']
    deadline = key['times_us']['whole_cpu'] - total
    lag_limit = deadline-key['R']
    for lag, s in [(lag_limit-1,1), (lag_limit,0), (lag_limit+1,-1)]:
        c=decode_case(3,*params(representative,p,2.85,.79),representative['down'],p['hidden'],p['intermediate'],pcie_lag_us=lag)
        close(c['combo_vs_whole_cpu_saving'],s)
    return dict(units='microseconds, bytes, decimal GB/s', seed=81523, checks=dict(tail_identity_exact=n, old_decode_differential=check_existing(layouts,p), gpu_threshold_boundary=3),
                last_cpu_thresholds=thresholds, decode_2x2=rows, combo_pcie_lag_break_even_us=lag_limit,
                group_fusion=tile_rows(), whole_expert_placement=placement(), integer_algebra=arithmetic())


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    args = cli.parse_args()
    result = generate()
    clean = lambda v: (round(v, 8) if isinstance(v,float) else {k:clean(x) for k,x in v.items()} if isinstance(v,dict) else [clean(x) for x in v] if isinstance(v,list) else v)
    payload = (json.dumps(clean(result), ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode('utf-8')
    if args.write:
        with RESULT.open('xb') as f:
            f.write(payload)
    else:
        assert RESULT.read_bytes() == payload, 'results.json differs from regeneration'
    print(result['checks'], 'cases:', len(result['decode_2x2']), len(result['last_cpu_thresholds']), len(result['group_fusion']), 'snapshot_bytes:', len(payload))


if __name__ == '__main__':
    main()
