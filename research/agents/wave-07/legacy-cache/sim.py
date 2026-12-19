"""Mathematical replay only. No runtime, device, model, or network interface."""
import argparse
import csv
import hashlib
import json
import math
import random
import runpy
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
W5 = HERE.parent.parent / 'wave-05' / 'cache'
W = runpy.run_path(str(W5 / 'sim.py'))
L, E, K, S, TAU, SCRATCH, COLD, GIB = (W[n] for n in ('L', 'E', 'K', 'S', 'TAU', 'SCRATCH', 'COLD', 'GIB'))
MIB = 1 << 20
WARM, EVAL = 96, 224
N = WARM + EVAL


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def periodic(u, resident, floor=2., gain=1.5, excluded=(), locked=()):
    c = sorted((e for e, h in u.items() if h >= floor and e not in resident and e not in excluded),
               key=lambda e: (-u[e], e))
    v = sorted((e for e in resident if e not in locked), key=lambda e: (u.get(e, 0.), e))
    return [(f32(u[a] - u.get(b, 0.)), a, b) for a, b in zip(c, v) if u[a] >= f32(u.get(b, 0.) + gain)]


def direct(u, resident, row, eligible, limit, inflight=(), locked=()):
    if limit <= 0:
        return [], []
    wanted = sorted((e for e in row if e not in resident and e in eligible), key=lambda e: -u[e])[:min(limit, 64)]
    selected = set(wanted)
    fetched = [e for e in row if e in selected]
    c = sorted((e for e in fetched if u[e] >= 1. and e not in inflight), key=lambda e: -u[e])
    v = sorted((e for e in resident if e not in row and e not in locked), key=lambda e: (u.get(e, 0.), e))
    pairs = [(a, b) for a, b in zip(c, v) if u[a] >= f32(u.get(b, 0.) + .5)]
    return fetched, pairs


def arena(need, available, limit, keep, head, allow=True):
    if limit < need + (max(keep, head) if allow else keep):
        return 'fallback' if allow else 'refuse'
    if available < need + keep:
        return 'fallback' if allow else 'warn'
    return 'load'


def fallback_budget(available, head):
    return available - head if available > head + GIB else 0


def clipped_budget(request, physical, commit, head):
    room = max(0, min(physical, commit)-head)
    return request if request <= room else max(0, room-GIB//4)


def profile_layout(max_cap, seed):
    rng = random.Random(seed ^ 0xf79b3)
    profiles = tuple(tuple(rng.sample(range(E), E)) for _ in range(L))
    order = rng.sample(range(L), L)
    places = []
    used = 0
    for e in range(E):
        for l in order:
            if used + S[l] <= max_cap:
                places.append((l, profiles[l][e]))
                used += S[l]
    return profiles, tuple(places)


def prefix(places, cap):
    total = 0
    for l, e in places:
        if total + S[l] > cap:
            break
        total += S[l]
        yield l, e


class Legacy:
    def __init__(self, policy, profiles, places, cap, seed):
        self.res = [set() for _ in range(L)]
        self.u = [{} for _ in range(L)]
        self.pin = []
        rng = random.Random(seed ^ 0x79bad)
        for _ in range(L):
            self.pin.append(set(rng.sample(range(E), 5*E//8)))
        self.mode = 0 if policy == 'periodic' else (1 if policy == 'fetch1' else 2)
        self.share = 95 if policy == 'fetch2_hi' else 51
        self.fetched = [False] * L
        self.pending = []
        self.profiles, self.places = profiles, places
        self.rank = [{e: i for i, e in enumerate(p)} for p in profiles]
        self.refill = self.resize(cap)
        self.every, self.n, self.decay = (2, 192, .92) if .15 <= sum(self.q)/(L*E) <= .65 else (4, 96, .70)
        self.decay = f32(self.decay)

    def land(self, t):
        if self.pending and self.pending[0] <= t:
            for l, e in self.pending[1]:
                self.res[l].add(e)
            self.pending = []

    def resize(self, cap):
        self.land(math.inf)
        q = [0] * L
        for l, _ in prefix(self.places, cap):
            q[l] += 1
        refill = 0
        for l in range(L):
            layer, u = self.res[l], self.u[l]
            if len(layer) > q[l]:
                victims = sorted(layer, key=lambda e: (u.get(e, 0.), -self.rank[l][e]))[:len(layer)-q[l]]
                layer.difference_update(victims)
            if len(layer) < q[l]:
                avail = (e for e in self.profiles[l] if e not in layer)
                for _ in range(q[l]-len(layer)):
                    layer.add(next(avail))
                    refill += S[l]
        self.q = q
        self.cap = cap
        return refill

    def step(self, t, token):
        self.land(t)
        miss = [0] * L
        extra = straight = taken = copies = 0
        for l, row in enumerate(token):
            r, u = self.res[l], self.u[l]
            miss[l] = sum(e not in r for e in row)
            for e in row:
                u[e] = f32(u.get(e, 0.) + 1.)
            if self.mode:
                f, pairs = direct(u, r, row, self.pin[l], (miss[l]*self.share) >> 8,
                                  self.pend_by_layer[l] if self.pending else ())
                self.fetched[l] |= bool(f)
                taken += len(f)
                straight += len(pairs)
                for a, b in pairs:
                    r.remove(b)
                    r.add(a)
        if (t+1) % self.every == 0 and not self.pending:
            choices = []
            for l, (u, r) in enumerate(zip(self.u, self.res)):
                blocked = self.pin[l] if self.mode == 2 and self.fetched[l] else ()
                choices.extend((g, l, a, b) for g, a, b in periodic(u, r, excluded=blocked))
                self.fetched[l] = False
                self.u[l] = {e: f32(h * self.decay) for e, h in u.items()}
            chosen = sorted(choices, key=lambda x: (-x[0], *x[1:]))[:self.n]
            if chosen:
                self.pend_by_layer = [set() for _ in range(L)]
                for _, l, a, b in chosen:
                    self.res[l].remove(b)
                    self.pend_by_layer[l].add(a)
                    extra += S[l]
                copies = len(chosen)
                self.pending = [t+2, [(l, a) for _, l, a, _ in chosen]]
        reserved = sum((len(r) + (len(self.pend_by_layer[l]) if self.pending else 0))*S[l]
                       for l, r in enumerate(self.res))
        assert reserved <= self.cap
        return miss, extra, reserved, straight, taken, copies, 0


class Wave:
    def __init__(self, policy, cap, start=()):
        self.policy = policy
        self.signals = [W['Signal']() for _ in range(L)] if policy != 'lru' else None
        self.c = W['Cache'](cap, 'switch_b' if policy != 'lru' else 'lru')
        self.refs = [()] * L
        self.overlap = [K/E] * L
        self.d, self.rec = 0., False
        for l, e in start:
            self.c.serial += 1
            self.c.order[l, e] = self.c.serial
            self.c.used += S[l]
        assert self.c.used <= cap

    def resize(self, cap):
        c = self.c
        if c.used > cap:
            if self.policy == 'lru' or self.rec:
                order = list(c.order)
            else:
                c.policy = 'switch_b'
                c.begin(self.signals)
                order = [k for _, _, k in sorted(c.heap)]
            for k in order:
                if c.used <= cap:
                    break
                del c.order[k]
                c.used -= S[k[0]]
        c.cap = cap
        return 0

    def step(self, t, token):
        c = self.c
        use_lru = self.policy == 'lru' or self.rec
        c.policy = 'lru' if use_lru else 'switch_b'
        c.begin(self.signals)
        miss = [len(c.serve(l, row)) for l, row in enumerate(token)]
        if use_lru and self.policy == 'witness':
            c.order = type(c.order)((k, c.serial - len(c.order) + j + 1) for j, k in enumerate(c.order))
        if self.policy == 'witness' and t >= 1:
            scores = []
            for l, row in enumerate(token):
                r = self.overlap[l]
                p_other = K*(1-r)/(E-K)
                n = sum(e in self.refs[l] for e in row)
                rec_brier = K + K*r*r + (E-K)*p_other*p_other - 2*(n*r + (K-n)*p_other)
                scores.append(self.signals[l].bank('switch').brier(row) - rec_brier)
                self.overlap[l] = .75*r + .25*n/K
            if t >= 16:
                self.d = .75*self.d + .25*sum(scores)/L
                was = self.rec
                self.rec = self.d > (.03 if was else .12)
                if self.rec and not was:
                    c.order = type(c.order)(sorted(c.order.items(), key=lambda kv: kv[1]))
        if self.signals:
            for sig, row in zip(self.signals, token):
                sig.add(row)
        self.refs = token
        assert c.used <= c.cap
        return miss, 0, c.used, 0, 0, 0, int(use_lru and self.policy == 'witness')


def trial(route, mode, policy, seed, gib, places_info=None):
    cap_hi = gib*GIB - SCRATCH
    profiles, places = places_info or (None, ())
    init = tuple(prefix(places, cap_hi))
    if policy in ('lru', 'switch_b', 'witness'):
        p = Wave(policy, cap_hi, init)
    else:
        p = Legacy(policy, profiles, places, cap_hi, seed)
    ds, stalls, xfer, peaks = [], [], [], []
    direct_n = eligible_n = periodic_n = rec_n = 0
    for t, token in enumerate(route):
        cap = 2*GIB - SCRATCH if mode == 'pressure' and WARM+80 <= t < WARM+152 else cap_hi
        resize = p.resize(cap) if t in (WARM+80, WARM+152) and mode == 'pressure' else 0
        miss, extra, peak, f, fe, sw, r = p.step(t, token)
        assert 0 <= peak <= cap
        if t >= WARM:
            ds.append(sum(n*s for n, s in zip(miss, S)))
            stalls.append(sum(n*tau for n, tau in zip(miss, TAU)))
            xfer.append(extra+resize)
            peaks.append(peak + SCRATCH)
            direct_n += f
            eligible_n += fe
            periodic_n += sw
            rec_n += r
    return dict(hit_byte_pct=100*(1-sum(ds)/(EVAL*COLD)), demand_B=sum(ds), extra_B=sum(xfer),
                demand_plus_extra_B=sum(ds)+sum(xfer), mean_ticks=sum(stalls)/EVAL, p95_ticks=W['q95'](stalls),
                event_first16_hit_pct=100*(1-sum(ds[112:128])/(16*COLD)),
                recovery_first16_hit_pct=100*(1-sum(ds[152:168])/(16*COLD)),
                pressure_peak_B=max(peaks[80:152]), peak_B=max(peaks),
                start_B=sum(S[l] for l, _ in init),
                direct_n=direct_n, fetched_n=eligible_n, periodic_n=periodic_n, recency_windows=rec_n)


def fixtures():
    assert not periodic({1: 1.9999}, {0})
    assert periodic({1: 2., 0: .5}, {0}) == [(1.5, 1, 0)]
    assert not periodic({1: 2., 0: .50001}, {0})
    assert not periodic({1: 8.}, set())
    assert direct({1: 1., 0: .5}, {0}, (1,), {1}, 1) == ([1], [(1, 0)])
    assert direct({1: 2., 0: .5}, {0}, (1, 0), {1}, 1) == ([1], [])
    assert direct({1: 2., 0: .5}, {0}, (1,), {1}, 1, {1}) == ([1], [])
    assert direct({1: 1., 2: 1.}, {0}, (2, 1), {1, 2}, 1) == ([2], [(2, 0)])
    assert not periodic({1: 8.}, {0}, excluded={1}) and periodic({1: 8.}, {0}, excluded={2})
    assert (5*51)>>8 == 0 and (6*51)>>8 == 1
    assert arena(16*GIB, 18*GIB, 20*GIB, 2*GIB, 4*GIB) == 'load'
    assert arena(16*GIB, 18*GIB, 20*GIB-1, 2*GIB, 4*GIB) == 'fallback'
    assert arena(16*GIB, 18*GIB-1, 20*GIB, 2*GIB, 4*GIB, False) == 'warn'
    assert fallback_budget(5*GIB, 4*GIB) == 0 and fallback_budget(5*GIB+1, 4*GIB) == GIB+1
    assert clipped_budget(10*GIB, 8*GIB, 7*GIB, 4*GIB) == 11*GIB//4
    # Capacity fragmentation and below-floor are separate from heat.
    g = 8
    whol = lambda lo, hi: max(0, hi//g - (lo+g-1)//g)
    assert whol(6, 14) == 0 and whol(7, 17) == 1
    p = 0.0
    for _ in range(10):
        p = f32(p+1)
        p = f32(p * f32(.7))
    assert 2.2 < p < 2.34
    # A->B at window 1, cold layer quota; copying only at end of 4, age=2 before 6.
    heat = {0: 0., 1: 4.}
    swaps = periodic(heat, {0})
    visibility = [[0], [0], [0], [0], [], [1], [1]]
    assert swaps == [(4., 1, 0)] and [1 in x for x in visibility] == [False]*5+[True]*2
    return dict(same_layer_no_slots='periodic and fetch cannot fill a layer that has no victim',
                pcie_q8_five_six=[(n*51)>>8 for n in (5, 6)],
                lag2_residency=visibility, lag2_route=[1]*7, lag2_LRU_hits=6, lag2_periodic_hits=2,
                borrowed_aligned_chunks_6_to_14=whol(6,14), borrowed_aligned_chunks_7_to_17=whol(7,17),
                fallback_exact_1GiB=0, fallback_over_1GiB_by_1_byte=GIB+1,
                independent_disjoint_6_plus_6_online_hit_ceiling=3)


def evaluate():
    records = []
    with (W5 / 'cache.csv').open(encoding='utf-8-sig', newline='') as fp:
        old = {(int(r['seed']), r['scenario'], int(r['gib']), r['policy']): r for r in csv.DictReader(fp)}
    for seed in W['SEEDS']:
        for scenario in W['SCENARIOS']:
            route = tuple(W['trace'](scenario, seed, N, WARM+EVAL//2))
            sha = hashlib.sha256(b''.join(struct.pack('<6H', *row) for token in route for row in token)).hexdigest()
            for mode, gib in (('static', 2), ('static', 8), ('static', 16), ('pressure', 8)):
                layout = profile_layout(gib*GIB - SCRATCH, seed)
                if mode == 'static' and gib == 8:
                    for p in ('lru', 'switch_b'):
                        r = trial(route, 'cold', p, seed, gib)
                        ref = old[seed, scenario, gib, p]
                        assert abs(r['hit_byte_pct']-float(ref['hit_byte_pct'])) < 1e-6
                        assert abs(r['mean_ticks']-float(ref['stall_ticks'])) < 1e-5
                        records.append(dict(seed=seed, scenario=scenario, gib=gib, mode='cold', policy=p, trace_sha256=sha, **r))
                policies = ['periodic', 'fetch1', 'fetch2', 'lru', 'switch_b', 'witness']
                if gib == 8:
                    policies.append('fetch2_hi')
                for p in policies:
                    r = trial(route, mode, p, seed, gib, layout)
                    records.append(dict(seed=seed, scenario=scenario, gib=gib, mode=mode, policy=p, trace_sha256=sha, **r))
    print(f'{len(records)} rows; 30 Wave-05 cold-start reference checks', flush=True)
    return records


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    gr = pa.add_mutually_exclusive_group(required=True)
    gr.add_argument('--self-test', action='store_true')
    gr.add_argument('--write', action='store_true')
    gr.add_argument('--check', action='store_true')
    a = pa.parse_args()
    assert __debug__, 'Run without -O.'
    tests = fixtures()
    if a.self_test:
        print(json.dumps(tests, sort_keys=True))
        return
    data = dict(scope='single-layer reveal, single-token windows, paired synthetic mathematics',
                warm=WARM, eval=EVAL, request_scratch_B=SCRATCH, full_cold_B_per_window=COLD,
                pressure_eval_range=[80, 152], fixtures=tests, records=evaluate())
    text = json.dumps(data, indent=2, ensure_ascii=False) + '\n'
    result = HERE / 'results.json'
    if a.write:
        result.write_bytes(text.encode('utf-8'))
    else:
        assert result.read_bytes() == text.encode('utf-8'), 'Recomputation differs.'
        print('Byte-for-byte verification passed.')


if __name__ == '__main__':
    main()
