"""Deterministic mathematical single-stream Decode simulation; Python standard library."""
import argparse
import csv
import heapq
import math
import random
from collections import Counter, OrderedDict, deque
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
L, E, K = 40, 384, 6
MIB, GIB, U = 1 << 20, 1 << 30, 46_080
LAYERS = HERE.parents[2] / 'data' / 'u-layers.csv'
SEEDS = (41, 173, 389)
SCENARIOS = ('iid', 'stable', 'shift', 'markov', 'flicker')
POLICIES = ('lru', 'slow_b', 'fast_b', 'switch_b', 'slow_t', 'switch_t')
TAX, PRICE = 14, .45


def load_sizes():
    with LAYERS.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    sizes = tuple(int(r['expert']) for r in rows)
    assert [int(r['layer']) for r in rows] == list(range(L))
    for r, s in zip(rows, sizes):
        assert sum(int(r[k]) for k in ('gate', 'up', 'down')) == s
        assert K * s == int(r['token']) and s % U == 0
    return sizes


S = load_sizes()
WEIGHT = tuple(4 if l % 4 < 2 else 1 for l in range(L))
RATE = tuple(U // k for k in WEIGHT)
TAU = tuple(s // b for s, b in zip(S, RATE))
SCRATCH = K * max(S)
COLD = K * sum(S)


def trace(name, seed, n, mid):
    rng = random.Random(seed)
    perms = [rng.sample(range(E), E) for _ in range(L)]
    exponents = (1.0, .8, 1.25, 1.5)
    cumulative = []
    for l in range(L):
        a = .65 if name == 'markov' else exponents[l % 4]
        total = 0.
        row = []
        for j in range(1, E + 1):
            total += j ** -a
            row.append(total)
        cumulative.append(row)
    prev = [()] * L
    from bisect import bisect_right
    for t in range(n):
        delta = 137 if (name == 'shift' and t >= mid) or (name == 'flicker' and t // 4 % 2) else 0
        token = []
        for l in range(L):
            if name == 'iid':
                row = rng.sample(range(E), K)
            else:
                row = [e for e in prev[l] if rng.random() < .60] if name == 'markov' else []
                while len(row) < K:
                    i = bisect_right(cumulative[l], rng.random() * cumulative[l][-1])
                    e = perms[l][(i + delta) % E]
                    if e not in row:
                        row.append(e)
                rng.shuffle(row)
            assert len(row) == K and len(set(row)) == K
            token.append(tuple(row))
        prev = token
        yield token


class Bank:
    def __init__(self, horizon):
        self.horizon = horizon
        self.q = deque()
        self.count = Counter()
        self.norm = 0

    def add(self, row):
        if len(self.q) == self.horizon:
            for e in self.q.popleft():
                n = self.count[e]
                self.norm += 1 - 2 * n
                if n == 1:
                    del self.count[e]
                else:
                    self.count[e] = n - 1
        for e in row:
            self.norm += 1 + 2 * self.count[e]
            self.count[e] += 1
        self.q.append(row)

    def probability(self, e):
        return self.count[e] / len(self.q) if self.q else K / E

    def brier(self, row):
        if not self.q:
            return K - K*K/E
        h = len(self.q)
        return K + self.norm/(h*h) - 2*sum(self.count[e] for e in row)/h


class Signal:
    def __init__(self):
        self.fast, self.slow = Bank(8), Bank(64)
        self.d, self.alarm, self.prev, self.overlap = 0., False, (), K / E

    def bank(self, mode):
        return self.fast if mode == 'fast' or (mode == 'switch' and self.alarm) else self.slow

    def add(self, row):
        if len(self.slow.q) >= 16:
            self.d = .75*self.d + .25*(self.slow.brier(row) - self.fast.brier(row))
            self.alarm = self.d > (.03 if self.alarm else .12)
        if self.prev:
            self.overlap = .75*self.overlap + .25*sum(e in self.prev for e in row)/K
        self.fast.add(row)
        self.slow.add(row)
        self.prev = row

    def forecast(self):
        if not self.prev:
            return []
        bank = self.bank('switch')
        h = len(bank.q)
        prev = set(self.prev)
        floor = h / (2 * E)
        denom = K*h - sum(bank.count[e] for e in prev) + (E - K)*floor
        scale = K*(1 - self.overlap) / denom
        pairs = [(self.overlap, e) for e in prev]
        pairs += [(min(1., (n+floor)*scale), e) for e, n in bank.count.items() if e not in prev]
        return sorted(pairs, key=lambda x: (-x[0], x[1]))


class Cache:
    def __init__(self, cap, policy):
        self.cap, self.policy = cap, policy
        self.order = OrderedDict()
        self.used = self.peak = 0
        self.heap = []
        self.serial = 0

    def begin(self, signals):
        if self.policy == 'lru':
            return
        mode, objective = self.policy.split('_')
        self.banks = [x.bank(mode) for x in signals]
        self.weight = WEIGHT if objective == 't' else (1,)*L
        self.heap = [self.entry(k) for k in self.order]
        heapq.heapify(self.heap)

    def entry(self, key):
        l, e = key
        return (self.banks[l].probability(e) * self.weight[l], self.order[key], key)

    def serve(self, l, row):
        s, order = S[l], self.order
        misses = tuple(e for e in row if (l, e) not in order)
        for e in row:
            key = l, e
            self.serial += 1
            if key in order:
                if self.policy == 'lru':
                    order.move_to_end(key)
                continue
            if s > self.cap:
                continue
            if self.policy == 'lru':
                while self.used + s > self.cap:
                    (ll, _), _time = order.popitem(last=False)
                    self.used -= S[ll]
            elif self.used + s > self.cap:
                victims, freed, value = [], 0, 0.
                while self.used + s - freed > self.cap:
                    v = heapq.heappop(self.heap)
                    size = S[v[2][0]]
                    freed += size
                    value += size * v[0]
                    victims.append(v)
                candidate = self.banks[l].probability(e) * self.weight[l] * s
                if candidate <= value:
                    for v in victims:
                        heapq.heappush(self.heap, v)
                    continue
                for v in victims:
                    del order[v[2]]
                self.used -= freed
            self.used += s
            order[key] = self.serial
            if self.policy != 'lru':
                heapq.heappush(self.heap, self.entry(key))
            assert 0 <= self.used <= self.cap
            self.peak = max(self.peak, self.used)
        return misses


def prior_sim(rows, warm, policy, gib):
    cap = gib * GIB - SCRATCH
    cache = Cache(cap, policy)
    signals = [Signal() for _ in range(L)] if policy != 'lru' else None
    missrows, alarms = [], []
    for t, token in enumerate(rows):
        cache.begin(signals)
        out = [cache.serve(l, row) for l, row in enumerate(token)]
        if t >= warm:
            missrows.append(out)
            alarms.append(sum(x.alarm for x in signals) if signals else 0)
        if signals:
            for sig, row in zip(signals, token):
                sig.add(row)
    return missrows, alarms, cache.peak


def forecast_rows(rows, warm):
    signals = [Signal() for _ in range(L)]
    for t, row in enumerate(rows):
        if t >= warm:
            yield [(sig.prev, sig.forecast()) for sig in signals]
        for sig, true in zip(signals, row):
            sig.add(true)


def q95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1]


def cache_stats(seq, alarms, peak):
    n = len(seq)
    mb = [sum(S[l]*len(m) for l, m in enumerate(row)) for row in seq]
    ms = [sum(TAU[l]*len(m) for l, m in enumerate(row)) for row in seq]
    num_miss = sum(len(m) for row in seq for m in row)
    mid = n//2
    a, b = slice(mid,mid+16), slice(mid+16,mid+48)
    return dict(eval_tokens=n, hit_count_pct=100*(1-num_miss/(n*K*L)),
                hit_byte_pct=100*(1-sum(mb)/(n*COLD)), miss_B_per_token=sum(mb)/n,
                stall_ticks=sum(ms)/n, p95_stall_ticks=q95(ms),
                event_first16_stall=sum(ms[a])/len(ms[a]), event_next32_stall=sum(ms[b])/len(ms[b]),
                eval_alarm_pct=100*sum(alarms)/(n*L), event_first16_alarm_pct=100*sum(alarms[a])/(len(ms[a])*L),
                peak_resident_B=peak, peak_total_with_scratch_B=peak+SCRATCH)


def window(l, horizon):
    # Layer zero assumes no trusted lookahead slot at the token boundary.
    return TAU[l]*horizon//100 if l else 0


def oracle_plan(m, service, slot, tax):
    return max((min(slot,j*service)-j*tax, -j) for j in range(m+1))


def prefetch(seq, futures, horizon, budget, policy, tax=TAX):
    token_time, token_gain = [], []
    wasted = useful = sent = demand = 0
    full = partial = wrong = issued = peak_waste = 0
    base = sum(100 + window(l,horizon) for l in range(L))
    for token, guess in zip(seq, futures):
        waste_token = savings = dispatches = 0
        stalling = 0
        for l, misses in enumerate(token):
            m, service, rate, slot = len(misses), TAU[l], RATE[l], window(l, horizon)
            stalling += m*service
            demand += m*S[l]
            if not slot or policy == 'none':
                continue
            prev, model = guess[l]
            reserved = 0
            if policy == 'oracle':
                _best, negative_j = oracle_plan(m, service, slot, tax)
                candidates = [(1., e) for e in misses[: -negative_j]]
            elif policy == 'last':
                candidates = [(1., e) for e in sorted(prev)]
            else:
                candidates = model
            resident = guess[l+L]  # snapshot of target layer before its route is revealed
            assert len({e for _,e in candidates}) == len(candidates)
            local_issued = local_saved = 0
            slot0 = slot
            for p, e in candidates:
                if local_issued == K or not slot:
                    break
                if e in resident:
                    continue
                a = min(service, slot)
                if policy != 'oracle':
                    a = min(a, (budget-waste_token-reserved)//rate)
                if a <= 0 or (policy == 'gate' and (p-PRICE*(1-p))*a <= tax):
                    break
                chunk = a*rate
                reserved += chunk  # worst-case budget reserved before seeing this layer
                slot -= a
                sent += chunk
                local_issued += 1
                if e in misses:
                    useful += chunk
                    local_saved += a
                    full += a == service
                    partial += a < service
                else:
                    wasted += chunk
                    wrong += 1
            assert 0 <= (slot0-slot)*rate <= min(SCRATCH, K*S[l])
            if policy != 'oracle':
                assert waste_token + reserved <= budget
            else:
                assert local_saved-tax*local_issued == _best
            waste_token += reserved-local_saved*rate
            savings += local_saved
            dispatches += local_issued
        assert waste_token <= budget
        peak_waste = max(waste_token, peak_waste)
        gain = savings - dispatches*tax
        token_gain.append(gain)
        token_time.append(base + stalling - gain)
        issued += dispatches
    n = len(seq)
    assert len(token_time) == len(futures) == n
    assert sent == useful+wasted and issued == full+partial+wrong and demand >= useful
    return dict(eval_tokens=n, timeline_base_ticks=base, total_ticks=sum(token_time)/n,
                p95_total_ticks=q95(token_time), mean_net_saved_ticks=sum(token_gain)/n,
                worse_token_pct=100*sum(x<0 for x in token_gain)/n, dispatches=issued,
                timed_full=full, useful_partial=partial, wrong_dispatches=wrong,
                sent_B=sent, useful_B=useful, wasted_B=wasted, peak_waste_B=peak_waste,
                baseline_demand_B=demand, remaining_demand_B=demand-useful,
                total_link_B=demand+wasted)


def combined(rows, warm, cap):
    """Independent target-layer snapshots for frozen switch_t cache replay."""
    signals = [Signal() for _ in range(L)]
    cache = Cache(cap, 'switch_t')
    out, guesses = [], []
    for t, token in enumerate(rows):
        cache.begin(signals)
        if t >= warm:
            pred = [(sig.prev, sig.forecast()) for sig in signals]
            residents = [set() for _ in range(L)]
            # Evictions by earlier layers can change the snapshot for each future layer.
            for l,e in cache.order:
                residents[l].add(e)
        m = []
        for l, row in enumerate(token):
            if t >= warm:
                # Later-layer residents can only disappear before that layer's reveal.
                residents[l] = {e for e in residents[l] if (l,e) in cache.order}
            m.append(cache.serve(l, row))
        if t >= warm:
            out.append(m)
            guesses.append(pred+residents)
        for sig, row in zip(signals, token):
            sig.add(row)
    return out, guesses


def interval_rows(rows, warm):
    last = {}
    intervals = []
    edge = warm*L-1
    for t, token in enumerate(rows):
        for l, row in enumerate(token):
            n = t*L+l
            for e in row:
                key = l,e
                if n > edge and key in last:
                    intervals.append((l,n-max(last[key],edge)))
                last[key]=n
    return intervals


def frac_bound(intervals, cap, n, time):
    # Each collected hit must retain bytes throughout a reuse interval. All layer
    # edges are pooled into one fractional byte-time constraint (a relaxation).
    remaining = cap*n*L
    score = 0.
    for l,gap in sorted(intervals, key=lambda x: -(WEIGHT[x[0]] if time else 1)/x[1]):
        cost = S[l]*gap
        value = TAU[l] if time else S[l]
        score += value * min(remaining,cost)/cost
        remaining -= min(remaining,cost)
        if not remaining:
            break
    return score/n


def toy():
    # Cache can retain only observed requests. Generate every feasible next state.
    a,b,c,d,e,f,g,h = range(8)
    layers=(0,1,0,1,0,1)
    route=((a,b,c,d,e,f),(a,b,c,d,e,f),(a,b,c,d,g,h),
           (a,b,c,d,g,h),(c,d,e,f,g,h),(c,d,e,f,g,h))
    sizes, service, cap = (2,3),(2,12),8
    dp = {frozenset(): (0, [])}
    lru = OrderedDict()
    lru_cost = 0
    for l, row in zip(layers,route):
        assert len(set(row)) == K
        req = frozenset((l,e) for e in row)
        nxt = {}
        lru_cost += len(req.difference(lru))*service[l]
        for e in row:
            k = l,e
            lru[k] = None
            lru.move_to_end(k)
            while sum(sizes[j] for j,_ in lru)>cap:
                lru.popitem(last=False)
        for state,(cost,path) in dp.items():
            cost += len(req-state)*service[l]
            pool = sorted(req|state)
            for k in range(min(len(pool),cap//min(sizes))+1):
                for choice in combinations(pool,k):
                    if sum(sizes[i] for i,_ in choice) <= cap:
                        x = frozenset(choice)
                        if x not in nxt or cost < nxt[x][0]:
                            nxt[x] = cost, path+[choice]
        dp = nxt
    exact, path = min(dp.values())
    return dict(toy_lru_ticks=lru_cost, toy_exact_offline_ticks=exact,
                toy_path='; '.join(str(x) for x in path))


def self_test():
    assert Counter(S) == {6912000:20, 7649280:14, 9123840:6}
    assert sum(S)*E == 115_228_016_640 and COLD == 1_800_437_760
    bank = Bank(2)
    for row in [(0,1,2,3,4,5),(1,2,3,4,5,6),(2,9,10,11,12,13)]:
        bank.add(row)
        assert sum(bank.count.values())==K*len(bank.q)
        assert bank.norm==sum(n*n for n in bank.count.values())
        assert abs(bank.brier(row)-sum((bank.probability(e)-(e in row))**2 for e in range(E)))<1e-12
    c = Cache(S[0], 'lru')
    assert len(c.serve(0,(0,1,2,3,4,5))) == 6
    assert len(c.serve(0,(5,4,3,2,1,0))) == 5  # snapshot hit even if later evicted during merge
    e = (0,1,2,3,4,5)
    rr = [[() for _ in range(L)]]
    ff = [[(e,[(1.,x) for x in e]) for _ in range(L)] + [set() for _ in range(L)]]
    rr[0][1] = (0,)
    orc = prefetch(rr,ff,55,0,'oracle')
    assert orc['useful_B'] == window(1,55)*RATE[1] and orc['useful_partial']==1
    assert orc['mean_net_saved_ticks'] == window(1,55)-TAX
    wrong_r = [[() for _ in range(L)]]
    waste = prefetch(wrong_r,ff,240,1_000_000,'last')
    assert waste['wasted_B'] == 990_720 and waste['mean_net_saved_ticks'] == -TAX
    assert prefetch(wrong_r,ff,240,0,'last')['sent_B'] == 0
    assert prefetch(rr,ff,240,0,'oracle')['timed_full'] == 1
    assert max(TAU)*K/E < TAX
    assert toy()['toy_exact_offline_ticks'] < toy()['toy_lru_ticks']
    print('self-test: sizes, causal bank moments, snapshot, partial/wrong/zero-budget oracle and toy OK')


def table(path, data, check):
    if check:
        import io
        stream = io.StringIO(newline='')
    else:
        stream = path.open('w',encoding='utf-8',newline='')
    w = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    if check:
        assert stream.getvalue() == path.read_text(encoding='utf-8'), f'determinism mismatch: {path.name}'
    stream.close()
    print(f'{path.name}: {len(data)} rows'+(' identical' if check else ''))


def run(stage, check):
    warm, n = 96,224
    cache_table, bounds_table, pf_table = [],[],[]
    for name in SCENARIOS:
        for seed in SEEDS:
            rows = list(trace(name,seed,warm+n,warm+n//2))
            if stage in ('cache','all'):
                intervals = interval_rows(rows,warm)
                for gib in (2,8,16):
                    cap = gib*GIB-SCRATCH
                    lower_b = COLD-frac_bound(intervals,cap,n,False)
                    lower_t = K*sum(TAU)-frac_bound(intervals,cap,n,True)
                    bounds_table.append(dict(scenario=name, seed=seed, gib=gib,
                        relaxed_lower_miss_B=lower_b, relaxed_lower_stall_ticks=lower_t,
                        cold_route_B=COLD, cold_stall_ticks=K*sum(TAU),
                        iid_online_hit_byte_upper_pct=100*cap/(E*sum(S)) if name=='iid' else '',
                        persistent_budget_B=cap, scratch_B=SCRATCH))
                    for p in POLICIES:
                        miss, alarm, peak = prior_sim(rows,warm,p,gib)
                        d = cache_stats(miss,alarm,peak)
                        assert d['stall_ticks']>=lower_t-1e-5 and d['miss_B_per_token']>=lower_b-1e-5
                        cache_table.append(dict(scenario=name,seed=seed,gib=gib,policy=p,**d))
            if stage in ('prefetch','all'):
                miss, guesses = combined(rows,warm,8*GIB-SCRATCH)
                assert miss == prior_sim(rows,warm,'switch_t',8)[0]
                for horizon in (55,240):
                    for mib in (64,256):
                        for tax in (TAX,0):
                            none = prefetch(miss,guesses,horizon,mib*MIB,'none',tax)
                            upper = prefetch(miss,guesses,horizon,mib*MIB,'oracle',tax)
                            for p,d in [('none',none),('last',None),('gate',None),('oracle',upper)]:
                                if d is None:
                                    d = prefetch(miss,guesses,horizon,mib*MIB,p,tax)
                                assert d['mean_net_saved_ticks']<=upper['mean_net_saved_ticks']+1e-8
                                pf_table.append(dict(scenario=name,seed=seed,gib=8,horizon_pct=horizon,
                                    waste_cap_MiB=mib,tax_ticks=tax,policy=p,**d))
    if cache_table:
        table(HERE/'cache.csv',cache_table,check)
        table(HERE/'bounds.csv',bounds_table,check)
    if pf_table:
        table(HERE/'prefetch.csv',pf_table,check)
    print(toy())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all','cache','prefetch'), default='all')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--verify', action='store_true', help='compare in memory, write no files')
    args = parser.parse_args()
    self_test()
    if not args.self_test:
        run(args.stage,args.verify)
