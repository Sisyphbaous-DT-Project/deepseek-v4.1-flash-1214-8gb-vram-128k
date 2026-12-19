"""Finite probability checks using only the Python standard library."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod


def residual(p, q):
    pos = tuple(max(0, x - y) for x, y in zip(p, q))
    total = sum(pos)
    return tuple(x / total for x in pos) if total else None


def retained_proposal():
    p = (F(1, 4), F(3, 8), F(3, 8))
    q = (F(1, 2), F(1, 4), F(1, 4))
    swap = (1, 0, 2)
    old = tuple(q[swap.index(i)] for i in range(3))
    remaining = residual(p, q)
    correct = [min(x, y) for x, y in zip(p, q)]
    wrong = correct.copy()
    for i, mass in enumerate(q):
        rejected = mass - min(p[i], mass)
        if not rejected:
            continue
        j = swap[i]
        for outcome, q2 in [(correct, tuple(F(k == j) for k in range(3))), (wrong, old)]:
            take = min(1, remaining[j] / q2[j])
            outcome[j] += rejected * take
            if take < 1:
                for k, f in enumerate(residual(remaining, q2)):
                    outcome[k] += rejected * (1 - take) * f
    assert tuple(correct) == p
    assert tuple(wrong) == (F(1, 4), F(1, 2), F(1, 4))
    print('retained: exact', *correct, '; stale', *wrong)


def block_verification():
    p, q = (F(1, 3), F(2, 3)), (F(2, 3), F(1, 3))
    iid = {s: prod(p[x] for x in s) for s in product(range(2), repeat=3)}
    results = {}
    for algorithm in ('token', 'block'):
        got = defaultdict(F)
        accepted = F(0)
        for draft in product(range(2), repeat=2):
            draw_mass = prod(q[x] for x in draft)
            ratios = [min(1, p[x] / q[x]) for x in draft]
            if algorithm == 'token':
                steps = (1 - ratios[0], ratios[0] * (1 - ratios[1]), prod(ratios))
                corrections = (residual(p, q), residual(p, q), p)
            else:
                w1 = ratios[0]
                w2 = min(1, w1 * p[draft[1]] / q[draft[1]])
                p1 = tuple(w1 * x for x in p)
                pos = sum(max(0, x - y) for x, y in zip(p1, q))
                h1 = pos / (pos + 1 - w1)
                steps = ((1 - w2) * (1 - h1), (1 - w2) * h1, w2)
                corrections = (residual(p, q), residual(p1, q), p)
            assert sum(steps) == 1
            for m, chance in enumerate(steps):
                if not chance:
                    continue
                accepted += draw_mass * chance * m
                for fix, cprob in enumerate(corrections[m]):
                    for tail in product(range(2), repeat=2 - m):
                        key = draft[:m] + (fix,) + tail
                        got[key] += draw_mass * chance * cprob * prod(p[x] for x in tail)
        assert got == iid
        results[algorithm] = accepted
    assert results == {'token': F(10, 9), 'block': F(11, 9)}
    print('block: horizon-3 joint law exact; E[accepted] token', results['token'], 'block', results['block'])


def weighted_transport():
    best = (None, None)
    best_full_accept = None
    # Row and column totals are 1/2; 2x2 transport is parametrized by the first entry.
    for k in range(21):
        t = F(k, 40)
        x = ((t, F(1, 2) - t), (F(1, 2) - t, t))
        assert all(sum(row) == F(1, 2) for row in x)
        assert all(sum(row[i] for row in x) == F(1, 2) for i in range(2))
        coords = ((0, 0), (0, 1), (1, 0))
        for choice in product((False, True), repeat=3):
            use = dict(zip(coords, choice))
            cost = tokens = accepted = F(0)
            for s, y in product(range(2), repeat=2):
                extend = use.get((s, y), False)
                accepted += x[s][y] * extend
                tokens += x[s][y] * (1 + extend)
                cost += x[s][y] * (5 if extend and y == 1 else 1)
            score = (cost / tokens, accepted)
            if best[0] is None or score[0] < best[0]:
                best = score
            if accepted == 1 and (best_full_accept is None or score[0] < best_full_accept):
                best_full_accept = score[0]
    assert best == (F(2, 3), F(1, 2)) and best_full_accept == F(3, 2)
    print('weighted transport: best bytes/token', best[0], 'at match', best[1], '; full match', best_full_accept)


def related_groups():
    same = {(0, 1): F(1, 4), (1, 0): F(1, 4), (2, 3): F(1, 4), (3, 2): F(1, 4)}
    mixed = {(i, j): F(1, 8) for i, j in product(range(4), repeat=2) if i // 2 != j // 2}
    for law, expected_pages in ((same, 1), (mixed, 2)):
        slot = [{i: sum(p for pair, p in law.items() if pair[d] == i)
                 for i in range(4)} for d in range(2)]
        assert all(v == F(1, 4) for s in slot for v in s.values())
        output = {i: sum(p / 2 for pair, p in law.items() if i in pair) for i in range(4)}
        assert all(v == F(1, 4) for v in output.values())
        assert sum(p * len({a // 2, b // 2}) for (a, b), p in law.items()) == expected_pages
    print('candidate dependence: same marginals and perfect match; one page versus two pages')


def retain_tree_and_account_io():
    next_law = {'a': (F(3, 4), F(1, 4)), 'b': (F(1, 4), F(3, 4))}
    joint = defaultdict(F)
    stale_joint = defaultdict(F)
    lazy_bytes = eager_bytes = F(0)
    for retained_table in (('a',), ('a', 'b')):
        cached = {prefix: next_law[prefix] for prefix in retained_table}
        for first in ('a', 'b'):
            row = cached[first] if first in cached else next_law[first]
            stale = cached[first] if first in cached else cached[retained_table[0]]
            for second, conditional in enumerate(row):
                joint[(first, second)] += conditional / 4
                stale_joint[(first, second)] += stale[second] / 4
            live = {'root', 'after_' + first}
            eager = live | {'after_' + prefix for prefix in retained_table}
            lazy_bytes += F(len(live), 4)
            eager_bytes += F(len(eager), 4)
    assert joint == {(first, second): p / 2 for first, law in next_law.items() for second, p in enumerate(law)}
    assert stale_joint[('b', 0)] == F(1, 4) and joint[('b', 0)] == F(1, 8)
    assert lazy_bytes == 2 and eager_bytes == F(11, 4)
    print('target-first: joint law exact; expected lazy pages', lazy_bytes, 'versus eager', eager_bytes)


def interval_certificate():
    # Enumerate the intervals determined by all possible CDF cutpoints.
    endpoints = (F(0), F(1, 4), F(3, 4), F(1))
    for true_pa in endpoints[1:3]:
        certified_mass = output_a = output_a_with_redraw = F(0)
        for lo, hi in zip(endpoints, endpoints[1:]):
            u, mass = (lo + hi) / 2, hi - lo
            definite = u < endpoints[1] or u > endpoints[2]
            if definite:
                certified_mass += mass
            output_a += mass * (u < true_pa)
            output_a_with_redraw += mass * ((u < true_pa) if definite else true_pa)
        cost = 1 + (1 - certified_mass) * 4
        assert output_a == true_pa and certified_mass == F(1, 2) and cost == 3
        assert output_a_with_redraw != true_pa
        print('certificate: p(a)', true_pa, '; redraw biased', output_a_with_redraw, '; cost', cost, 'versus 5')


def high_acceptance():
    alpha = F(19, 20)
    k = 4
    total = sum(alpha**i for i in range(k + 1))
    assert total == F(723901, 160000)
    assert (k + 1) / total == F(800000, 723901) > 1
    print('high acceptance: emitted', total, '; accepted fraction', (total - 1) / k, '; relative I/O', (k + 1) / total)


if __name__ == '__main__':
    retained_proposal()
    block_verification()
    weighted_transport()
    related_groups()
    retain_tree_and_account_io()
    interval_certificate()
    high_acceptance()
