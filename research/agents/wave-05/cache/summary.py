"""Recompute report summaries and check delivered CSV conservation independently."""
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / (name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def grouped(data, dims):
    groups = defaultdict(list)
    for d in data:
        groups[tuple(d[k] for k in dims)].append(d)
    return groups


def avg(ds, *cols):
    return [mean(float(d[col]) for d in ds) for col in cols]


def check_and_print():
    c, b, p = map(rows, ('cache', 'bounds', 'prefetch'))
    names = ('iid','stable','shift','markov','flicker')
    ps = ('lru','slow_b','fast_b','switch_b','slow_t','switch_t')
    keys = ('scenario','seed','gib')
    bg = {tuple(r[k] for k in keys):r for r in b}
    assert len(c)==270 and len(b)==len(bg)==45 and len(p)==480
    assert len({tuple(r[k] for k in keys+('policy',)) for r in c})==len(c)
    for r in c:
        d = bg[tuple(r[k] for k in keys)]
        assert int(r['peak_total_with_scratch_B']) == int(r['peak_resident_B'])+int(d['scratch_B']) <= int(r['gib'])*(1<<30)
        assert abs(100*(1-float(r['miss_B_per_token'])/float(d['cold_route_B']))-float(r['hit_byte_pct']))<1e-9
        assert float(r['stall_ticks'])>=float(d['relaxed_lower_stall_ticks'])-1e-5
        assert float(r['miss_B_per_token'])>=float(d['relaxed_lower_miss_B'])-1e-5
    frozen = {(r['scenario'],r['seed']):r for r in c if r['policy']=='switch_t' and r['gib']=='8'}
    pg = grouped(p, ('scenario','seed','horizon_pct','waste_cap_MiB','tax_ticks'))
    assert len(pg)==120
    for (name, seed, *_params), rr in pg.items():
        assert {r['policy'] for r in rr} == {'none','last','gate','oracle'}
        groups = {r.pop('policy'): {k:float(v) for k,v in r.items() if k!='scenario'} for r in (x.copy() for x in rr)}
        ref = frozen[name,seed]
        assert groups['none']['baseline_demand_B'] == int(ref['eval_tokens'])*float(ref['miss_B_per_token'])
        assert abs(groups['none']['total_ticks']-groups['none']['timeline_base_ticks']-float(ref['stall_ticks']))<1e-8
        for z in groups.values():
            assert z['baseline_demand_B']==groups['none']['baseline_demand_B']
            assert z['total_link_B'] == z['baseline_demand_B']+z['wasted_B']
            assert z['total_link_B'] == z['remaining_demand_B']+z['sent_B']
            assert z['sent_B'] == z['useful_B']+z['wasted_B']
            assert z['dispatches'] == z['timed_full']+z['useful_partial']+z['wrong_dispatches']
            assert z['peak_waste_B']<=z['waste_cap_MiB']*(1<<20)
            assert abs(groups['none']['total_ticks']-z['total_ticks']-z['mean_net_saved_ticks'])<1e-8
            assert groups['oracle']['mean_net_saved_ticks']>=z['mean_net_saved_ticks']-1e-8
        assert groups['oracle']['wasted_B']==groups['none']['sent_B']==0
    print('Validated 270 cache, 45 bound and 480 prefetch rows; budget, byte conservation, and bounds OK.')
    cg = grouped(c,('scenario','gib','policy'))
    gg = grouped(b,('scenario','gib'))
    def fmt(vals):
        return '/'.join(f'{v:.2f}' for v in vals)
    print('8GiB: policy = hit_byte_pct / stall_ticks / p95_stall / first16 / next32 / first16_alarm')
    for name in names:
        print(name, *(f'{pol} '+fmt(avg(cg[name,'8',pol], 'hit_byte_pct','stall_ticks','p95_stall_ticks','event_first16_stall','event_next32_stall','event_first16_alarm_pct')) for pol in ps),
              'bound '+fmt(avg(gg[name,'8'],'relaxed_lower_stall_ticks','relaxed_lower_miss_B')),sep=' | ')
    print('2/8/16 GiB stall, switch_t versus lru:')
    for name in names:
        print(name, *(fmt([avg(cg[name,gib,p],'stall_ticks')[0] for p in ('switch_t','lru')]) for gib in ('2','8','16')))
    print('Prefetch: gain ticks / percent of same-window none / wasted MiB per token / worse token percent / mean p95 / wasted fraction of sent percent')
    pgg = grouped(p,('scenario','horizon_pct','waste_cap_MiB','tax_ticks','policy'))
    for name,h,cap,tax in product(names,('55','240'),('64','256'),('14','0')):
        T0 = avg(pgg[name,h,cap,tax,'none'],'total_ticks')[0]
        vals=[]
        for mode in ('last','gate','oracle'):
            ds = pgg[name,h,cap,tax,mode]
            g, w, sent, neg, q, n = avg(ds,'mean_net_saved_ticks','wasted_B','sent_B','worse_token_pct','p95_total_ticks','eval_tokens')
            vals.append(f'{mode} '+fmt([g,100*g/T0,w/n/(1<<20),neg,q,100*w/sent if sent else 0]))
        print(f'{name}/{h}/{cap}/{tax} base={T0:.2f}', *vals,sep=' | ')


if __name__ == '__main__':
    check_and_print()
