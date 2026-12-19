"""有限概率空间、账本复算和反例；只读取本地数学模块及其元数据。"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import accumulate
from math import comb, prod
from pathlib import Path
import hashlib
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from speculation import model as m


def cuts(n):
    for mask in range(1 << (n - 1)):
        edges = [0, *(i for i in range(1, n) if mask & (1 << (i - 1))), n]
        yield tuple(b - a for a, b in zip(edges, edges[1:]))


def outcomes(p):
    for j in range(len(p) + 1):
        yield j, prod(p[:j]) * (1 - p[j] if j < len(p) else 1)


def sumdist(n, p, t, q):
    def binom(i, size, prob):
        return comb(size, i) * prob**i * (1 - prob)**(size-i)
    return [sum(binom(i, n, p) * binom(k-i, t, q)
                for i in range(max(0, k-t), min(n, k)+1)) for k in range(n+t+1)]


def convolution(a, b):
    out = [0.] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def cold_dist(b, h, r, r_hot):
    r_cold = (r - h * r_hot) / (1-h)
    assert 0 <= r_cold <= 1
    fresh_hot = h * (1-r_hot) / (1-r)
    fresh_cold = 1 - fresh_hot
    states = {(False, 0): h, (True, 1): 1-h}
    for _ in range(b-1):
        nxt = defaultdict(float)
        for (cold, k), p in states.items():
            repeat = r_cold if cold else r_hot
            nxt[False, k] += p * (1-repeat) * fresh_hot
            nxt[True, k+1] += p * (1-repeat) * fresh_cold
            nxt[cold, k] += p * repeat
        states = nxt
    lane = [sum(states.get((cold, k), 0.) for cold in (False, True)) for k in range(b+1)]
    out = [1.]
    for _ in range(6):
        out = convolution(out, lane)
    return out


def inverse_cache(tag, h):
    a = m.target(131072, tag)
    p = [i**(-.6) for i in range(1, 385)]
    cumulative = [0., *accumulate(.8 * x / sum(p) + .2/384 for x in p)]
    i = next(i for i in range(384) if cumulative[i+1] >= h)
    fraction = (i + (h-cumulative[i])/(cumulative[i+1]-cumulative[i])) / 384
    return fraction * a.ex / (2**30 * .93)


def draft_recount(q, bw):
    p = [i**(-.65) for i in range(1,129)]
    p = [x * 3 / sum(p) for x in p]
    assert max(p) <= 1
    def weighted_prefix(xs, flat_slots):
        j, rem = divmod(flat_slots, 3)
        return 3 * sum(xs[:j]) + (rem * xs[j] if rem else 0.)
    u = [1-(1-pi)**5 for pi in p]
    miss = 3*sum(u) - weighted_prefix(u, q['slots']+q['host_slots'])
    disk = miss * 9123840 * 1.002 / 1e9
    gpu_share = weighted_prefix(p, q['slots']) / 9
    moe_ops = 45 * 3*5120*2304 / 1e9
    time = disk/bw + 6.5795136/500 + moe_ops*((1-gpu_share)/65 + gpu_share/300) + .012
    return time, disk


def segment_recount(n, tag, b, bw, h, r, profile, r_hot=None):
    a = m.target(n, tag)
    p = (sumdist(6, 1-h, 6*(b-1), (1-h)*(1-r)) if r_hot is None
         else cold_dist(b, h, r, r_hot))
    old_step = a.step(n+512, b=b, verify=True)
    non = sum(old_step[k] for k in ('dense_s','router_s','attn_s','sync_s','pcie_s','ple_s'))
    cost = io = 0.
    for i, (size, _, _, rate) in enumerate(a.rows):
        lay = a.h['layers'][i]
        one = a.ew/1e9/(.79*rate)
        down = one/3 if tag == 'stc_proxy' else a.ew/3/1e9/(.79*a.c.cpu_dot.get(lay['down_q'], a.c.cpu_dot['other']))
        serve = 6*b*one / (1+.65*(1-1/b) if profile == 'fastcpu' else 1.)
        weight = size*1.002/1e9
        for k, pk in enumerate(p):
            if not k:
                layer = serve
            elif b == 1:
                end = max([serve, *(j*weight/bw+(k+1-j)*one for j in range(1,k+1))])
                layer = min(end, max(serve, k*weight/bw+down)+.00005)
            else:
                tail = 1 + (b-1)*(1-k/(6*b))
                layer = max(serve, k*weight/bw+down*tail+.00005)
            cost += pk * layer
            io += pk * k * weight
    return non + cost, io, non


def recount(n=131072, tag='u', kind='MRE', host=1, slots=0, bw=2.85, a=.8, r=.30,
            h=None, profile='cpu', r_hot=None):
    q = m.placement(n, tag, kind, host, slots)
    h = q['hit'] if h is None else h
    p = (a,) * 5 if isinstance(a, (int,float)) else a
    draft, disk = (draft_recount(q, bw) if kind == 'MRE' else
                   (.002, 0.) if kind == 'lookup' else (0., 0.))
    seg = {b: segment_recount(n, tag, b, bw, h, r, profile, r_hot) for b in range(1,7)}
    for nrows in ([1] if kind == 'AR' else range(2,7)):
        for plan in cuts(nrows):
            y = sec = io = rows = non = 0.
            for j, prob in outcomes(p[:nrows-1]):
                computed = j+1
                s, x, ov = draft, disk, 0.
                for start, b in zip(accumulate((0, *plan)), plan):
                    if start > j:
                        break
                    if start+b > j:
                        computed = start+b
                    t, bytes_, other = seg[b]
                    s += t + q['upload_s'] + (.003 if start else 0)
                    ov += other
                    x += bytes_
                y += prob*(j+1)
                rows += prob*computed
                rollback = (.006 if j < nrows-1 else 0) + .003*(computed-j-1)
                sec += prob*(s + rollback)
                io += prob*x
                non += prob*ov
            yield dict(plan='+'.join(map(str, plan)), Y=y, sec=sec, verify_rows=rows, io_per_tok=io/y,
                       tps=y/sec, h=h, non_s=non, draft_s=draft)


class MathCheck(unittest.TestCase):
    def test_anchor_and_ratio(self):
        p = (F(4,5),)*5
        states = list(outcomes(p))
        self.assertEqual(sum(w for _, w in states), 1)
        y = sum(w*(j+1) for j,w in states)
        rows = sum(w*(2 if j < 2 else 4 if j < 4 else 6) for j,w in states)
        self.assertEqual(y, F('3.68928'))
        self.assertEqual(rows, F('4.0992'))
        self.assertEqual(rows-y, F('.40992'))
        self.assertEqual(1-p[0]**5, F('.67232'))
        self.assertEqual(sum(len(tuple(cuts(n))) for n in range(2,7)), 62)
        self.assertNotEqual((F(1,2)*1+F(1,2)*2)/(F(1,2)*1+F(1,2)*4), F(1,2)*1+F(1,2)*F(2,4))
        rows = {v['plan']:v for v in m.cycle(kind='lookup', a=0)}
        self.assertEqual(rows['1+5']['Y'], 1)
        self.assertEqual(rows['1+5']['verify_rows'], 1)
        self.assertEqual(rows['6']['verify_rows'], 6)

    def test_proposal_selection_and_reach_conditional(self):
        fair = {'a':F(1,2), 'b':F(1,2)}
        picked = defaultdict(F)
        for draft, p in fair.items():
            if draft == 'a':
                picked[draft] += p
            else:
                for token, q in fair.items():
                    picked[token] += p*q
        self.assertEqual(picked, {'a':F(3,4), 'b':F(1,4)})
        freq, reached_cost, unused_cost = F(4,5), F(3), F(1)
        self.assertEqual(freq * reached_cost, F(12,5))
        self.assertEqual(freq * (freq*reached_cost + (1-freq)*unused_cost), F(52,25))

    def test_same_hit_reuse_different_cold_union(self):
        for perm, answer in [((0,1,3,4,5,6,7,2), F(3,2)), ((1,0,2,3,5,6,7,4), F(5,4))]:
            self.assertEqual(sum(i == j for i,j in enumerate(perm))/8, .25)
            self.assertEqual(sum(j < 2 for j in perm)/8, .25)
            self.assertEqual(sum(F(len({i,j}-{0,1}),8) for i,j in enumerate(perm)), answer)
        self.assertEqual(F(3,4)*(2-F(1,4)), F(21,16))
        for b in range(1,7):
            for h,r in [(0,0),(1,1),(.25,.25),(.3,.8),(.5,0)]:
                p = sumdist(6, 1-h, 6*(b-1), (1-h)*(1-r))
                self.assertAlmostEqual(sum(p), 1)
                for x,y in zip(p,m.dist(b,h,r)):
                    self.assertAlmostEqual(x,y)
        b,h,r = 6,.25,.25
        for r_hot in (0., 1.):
            p = cold_dist(b,h,r,r_hot)
            self.assertAlmostEqual(sum(p),1)
            r_cold = (r-h*r_hot)/(1-h)
            self.assertAlmostEqual(sum(k*x for k,x in enumerate(p)),6*(1-h)*(1+(b-1)*(1-r_cold)))

    def test_full_recount(self):
        for kw in ({'kind':'AR','host':0}, {}, {'slots':48,'host':0},
                   {'tag':'stc_proxy','kind':'lookup','host':0,'r':.8},
                   {'h':.6,'r':.95,'a':.9,'profile':'fastcpu'},
                   {'a':(.92,.7,.55,.4,.3),'r':0.}):
            base = dict(kind='MRE',host=1) | kw
            observed = {v['plan']:v for v in m.cycle(**base)}
            computed = {v['plan']:v for v in recount(**base)}
            self.assertEqual(observed.keys(), computed.keys())
            for plan, v in computed.items():
                for name in ('Y','verify_rows','sec','io_per_tok','tps','draft_s','non_s'):
                    self.assertAlmostEqual(v[name], observed[plan][name], places=9)

    def test_capacity_and_bandwidth_counterexamples(self):
        q = m.placement(524288,'u','AR',0)
        self.assertLessEqual(q['vram'],4.95)
        self.assertLessEqual(q['ram'],15.)
        # Regression for the old stale pre-migration fit=false. The new slab plan has room.
        self.assertTrue(q['fit'])
        self.assertEqual(q['moved'], 5)
        self.assertFalse(m.placement(524288,'u','MRE',1,extra=4096)['fit'])
        v = m.winner(tag='u', kind='MRE', slots=48, h=.6)
        self.assertLess(v['cache'], 8)
        self.assertAlmostEqual(inverse_cache('u', .6), 43.8825782808, places=8)
        self.assertAlmostEqual(inverse_cache('stc_proxy', .6), 29.1112927170, places=8)
        a = m.target(131072,'u')
        best = m.winner(kind='MRE',host=1)
        self.assertAlmostEqual(a.step(131584, b=1, verify=True)['ple_B'], 172339.2)
        self.assertGreater(a.step(131584, b=1, verify=True)['ple_B']/1e9*best['verify_rows']/best['Y'], 0)
        # The earlier shortcut asserted at 6 GB/s. Now verify a general direct timing recurrence.
        v=m.winner(tag='stc_proxy',kind='MRE',host=1,bw=6.)
        self.assertGreater(v['tps'],0)
        co=m.kernel(131072,'stc_proxy',1,6.,'cpu')
        for k in range(7):
            total=0.
            for size,_,_,rate in m.target(131072,'stc_proxy').rows:
                c=3*5120*2304/(.79*rate*1e9);w=size*1.002/6e9
                t=(6-k)*c
                for j in range(k):
                    start=max(t,j*w+2*w/3);split=max(start+2*c/3,(j+1)*w)+c/3
                    t=max(t,(j+1)*w)+c
                total+=min(t,split+.00005) if k else t
            self.assertAlmostEqual(co[k],total,places=10)


def display():
    for tag,kind,host,overrides in [
        ('u','AR',0,{}), ('u','MRE',1,{}), ('stc_proxy','MRE',1,{}), ('stc_proxy','lookup',0,{}),
        ('stc_proxy','lookup',0,{'r':.8}), ('stc_proxy','lookup',0,{'r':.8,'bw':2.28}),
        ('stc_proxy','MRE',1,{'r':.8,'a':.65}), ('stc_proxy','MRE',1,{'r':.95}),
        ('u','MRE',1,{'h':.6,'r':.8}), ('u','MRE',1,{'h':.6,'r':.95,'a':.9,'profile':'fastcpu'}),
        ('u','MRE',1,{'h':.6,'r':.95,'a':1.,'profile':'fastcpu'}),
        ('stc_proxy','MRE',1,{'r':.8,'a':.9,'bw':3.15,'profile':'fastcpu'}),
    ]:
        q = max(recount(tag=tag,kind=kind,host=host,**overrides),key=lambda x:x['tps'])
        print(tag,kind,overrides,q['plan'],*(f'{q[k]:.6f}' for k in ('h','Y','sec','tps','io_per_tok')))
    for r_hot in (0.,.30,1.):
        q = max(recount(r=.30,r_hot=r_hot),key=lambda x:x['tps'])
        print('same h/r, varying r_hot',r_hot,q['plan'],*(f'{q[k]:.6f}' for k in ('tps','io_per_tok')))
    for tag in ('u','stc_proxy'):
        v = m.winner(kind='MRE',host=1,tag=tag)
        reaches = [.8**i for i in (0,2,4)]
        fixed = v['draft_s'] + v['non_s'] + v['upload_s']*sum(reaches) + .003*sum(reaches[1:]) + v['rollback']
        print(tag, 'fixed_s',fixed, 'min_expert_BW', *[v['io_per_tok']*v['Y']/(v['Y']/rate-fixed) for rate in (3,5)])
    ar = m.winner(tag='stc_proxy',kind='AR')['sec']+.002
    yes = m.winner(tag='stc_proxy',kind='lookup',r=.8)
    print('lookup coverage 25%', (1+.25*(yes['Y']-1))/(ar+.25*(yes['sec']-ar)),
          'coverage for 3 tok/s', (3*ar-1)/((yes['Y']-1)-3*(yes['sec']-ar)))


if __name__ == '__main__':
    print('model sha256:', hashlib.sha256((ROOT/'speculation/model.py').read_bytes()).hexdigest())
    tests = unittest.main(exit=False)
    if not tests.result.wasSuccessful():
        sys.exit(1)
    display()
