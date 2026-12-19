"""Exact finite enumeration of a candidate-dependent target-row stopping rule."""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product


A, B, C = range(3)
FAIR = (F(1, 2), F(1, 2))


def atoms(law):
    return ((x, mass) for x, mass in enumerate(law) if mass)


def couple(p, q, x, wrong_residual=False):
    assert q[x] > 0
    a = min(F(1), p[x] / q[x])
    if a:
        yield x, True, a
    if a < 1:
        excess = tuple(max(t - d, 0) for t, d in zip(p, q))
        r = p if wrong_residual else tuple(e / sum(excess) for e in excess)
        for y, mass in atoms(r):
            yield y, False, (1 - a) * mass


def tv(left, right):
    assert sum(left.values()) == sum(right.values()) == 1
    return sum(abs(left.get(x, 0) - right.get(x, 0)) for x in left.keys() | right.keys()) / 2


def labels(law):
    return {''.join('ABC'[x] for x in key): str(mass) for key, mass in sorted(law.items()) if mass}


def target(h):
    return [(F(2, 8), F(3, 8), F(3, 8)),
            (F(4, 8), F(1, 8), F(3, 8)),
            (F(1, 8), F(5, 8), F(2, 8))][(len(h) + (h[-1] if h else 0)) % 3]


def proposal(h, xs):
    return [(F(5, 8), F(2, 8), F(1, 8)),
            (F(2, 8), F(4, 8), F(2, 8)),
            (F(3, 8), F(2, 8), F(3, 8))][(sum(h) + len(xs) + (xs[-1] if xs else 0)) % 3]


@lru_cache(None)
def blocks(h, width):
    leaves = [((), (), F(1))]
    for _ in range(width):
        leaves = [(xs + (x,), qs + (q,), prob * w)
                  for xs, qs, prob in leaves for q in (proposal(h, xs),) for x, w in atoms(q)]
    assert sum(prob for _, _, prob in leaves) == 1
    return leaves


def target_row(h, row):
    x = h[-1]
    return ({'a', 'shared'}, {'b0', 'b1', 'b2'}, {'c', 'shared'})[x] | {f'parity{row % 2}'}


def terminal(h, length, eos):
    return len(h) == length or (eos and h[-1:] == (C,))


@lru_cache(None)
def round_law(h, length, eos, width, budget, mode):
    out = defaultdict(F)
    if mode == 'ar':
        return {(x,): mass for x, mass in atoms(target(h))}
    if mode == 'plain-bonus':
        assert width >= 2
        width -= 1  # Match the maximum output count of the forced-close policy.
    for xs, qs, weight in blocks(h, width):
        mass = weight
        paid = {'anchor'}
        for j, (x, q) in enumerate(zip(xs, qs)):
            prev = xs[:j]
            p = target(h + prev)
            row = target_row(h + prev + (x,), j + 1)
            close = mode in ('stop', 'drop') and (len(paid | row) > budget or j == width - 1)
            if close and mode == 'drop':
                for y, prob in atoms(p):
                    out[prev + (y,)] += mass * prob
                break
            survive = F(0)
            for y, accepted, prob in couple(p, q, x):
                emitted = prev + (y,)
                if close or not accepted or terminal(h + emitted, length, eos):
                    out[emitted] += mass * prob
                else:
                    survive += mass * prob
            if not survive:
                break
            paid |= row
            assert mode != 'stop' or len(paid) <= budget
            mass = survive
        else:
            assert mode == 'plain-bonus'
            for y, prob in atoms(target(h + xs)):
                out[xs + (y,)] += mass * prob
    assert sum(out.values()) == 1
    return dict(out)


def stream(length, eos, width, budget, mode):
    @lru_cache(None)
    def walk(h):
        if terminal(h, length, eos):
            return {h: F(1)}
        out = defaultdict(F)
        for tail, w in round_law(h, length, eos, width, budget, mode).items():
            for key, prob in walk(h + tail).items():
                out[key] += w * prob
        return dict(out)
    return walk(())


def single(p, q, mode):
    out = defaultdict(F)
    for x, mass in atoms(q):
        if mode == 'drop-B' and x == B:
            exits = ((y, False, prob) for y, prob in atoms(p))
        elif mode == 'keep-A-without-test' and x == A:
            exits = ((x, True, F(1)),)
        else:
            exits = couple(p, q, x, wrong_residual=(mode == 'wrong-residual'))
        for y, _, prob in exits:
            out[y] += mass * prob
    return out


def counterexamples():
    skew = (F(3, 4), F(1, 4))
    assert single(FAIR, FAIR, 'standard')[A] == F(1, 2)
    assert single(FAIR, FAIR, 'drop-B')[A] == F(3, 4)
    assert single(FAIR, skew, 'keep-A-without-test')[A] == F(3, 4)
    assert single(FAIR, skew, 'wrong-residual')[A] == F(5, 8)
    p, q = (F(0), F(1, 4), F(3, 4)), (F(1, 2), F(1, 2), F(0))
    assert tuple(single(p, q, 'standard').get(x, 0) for x in range(3)) == p

    ref = {key: F(1, 4) for key in product(range(2), repeat=2)}
    future = defaultdict(F)
    for x1, x2, fresh in product(range(2), repeat=3):
        future[x1, fresh if x2 == A else x2] += F(1, 8)
    assert tv(future, ref) == F(1, 4)
    assert sum(future[A, y] for y in range(2)) == F(1, 2)

    shared_wrong, shared_right, stale = (defaultdict(F) for _ in range(3))
    for latent, mass in atoms(FAIR):
        x1 = x2 = latent
        cond = tuple(F(x == x1) for x in range(2))
        for y, _, w in couple(FAIR, FAIR, x2):
            shared_wrong[x1, y] += mass * w
        for y, _, w in couple(FAIR, cond, x2):
            shared_right[x1, y] += mass * w
            if x1 == B:
                stale[x1, y] += mass * w
        if x1 == A:
            stale[x1, x2] += mass
    assert tv(shared_wrong, ref) == F(1, 2)
    assert tv(shared_right, ref) == 0
    assert tv(stale, ref) == F(1, 4)

    cuts = (F(0), F(2, 3), F(3, 4), F(1))
    rng = defaultdict(F)
    for lo, hi in zip(cuts, cuts[1:]):
        u = (lo + hi) / 2
        x = A if u < skew[A] else B
        accepted = u < min(F(1), FAIR[x] / skew[x])
        rng[x if accepted else B] += hi - lo  # Correct residual is the point mass on B.
    assert rng[A] == F(2, 3)
    print('counterexamples | P(A): drop=3/4 unconditional_keep=3/4 wrong_residual=5/8 shared_rng=2/3')
    print('future-dependent stop:', labels(future), 'TV=1/4')
    print('shared latent, wrong marginals:', labels(shared_wrong), 'TV=1/2')
    print('shared latent, correct conditionals:', labels(shared_right), 'TV=0')
    print('stale suffix after close:', labels(stale), 'TV=1/4')


def budget_witness():
    q = (F(3, 4), F(1, 4))
    expected = [(F(1), F(1), F(1)), (F(3, 2), F(3, 2), F(1, 2)),
                (F(3, 2), F(3, 2), F(1, 2)), (F(7, 4), F(9, 4), F(1, 4))]
    for budget, want in zip(range(1, 5), expected):
        out, shut = defaultdict(F), defaultdict(F)
        ey = ec = closed = F(0)
        high = 0
        for (x, wx), (x2, w2) in product(atoms(q), repeat=2):
            cost = (1, 3)[x]
            close = 1 + cost > budget
            for y, accepted, w in couple(FAIR, q, x):
                full = accepted and not close
                weight = wx * w2 * w
                paid = 1 + (cost if full else 0)
                ey += weight * (1 + full)
                ec += weight * paid
                high = max(high, paid)
                closed += weight * (not full)
                if close:
                    shut[y] += weight
                if full:
                    for y2, _, z in couple(FAIR, q, x2):
                        out[y, y2] += weight * z
                else:
                    for y2, z in atoms(FAIR):  # Fresh exact continuation in the new round.
                        out[y, y2] += weight * z
        assert (ey, ec, closed) == want
        assert high <= budget and tv(out, {key: F(1, 4) for key in product(range(2), repeat=2)}) == 0
        conditional = str(shut[A] / sum(shut.values())) if shut else '-'
        print(f'budget={budget}: E[Y]={ey}, E[cold]={ec}, max={high}, P(end at 1)={closed}, P(Y1=A|budget close)={conditional}')


def main():
    counterexamples()
    cap, width = 5, 3
    for eos, size in ((False, 243), (True, 63)):
        ref = stream(cap, eos, width, 1, 'ar')
        assert len(ref) == size
        for budget in range(1, 8):
            assert tv(ref, stream(cap, eos, width, budget, 'stop')) == 0
        assert tv(ref, stream(cap, eos, width, 1, 'plain-bonus')) == 0
        wrong = tv(ref, stream(cap, eos, width, 4, 'drop'))
        assert wrong > 0
        print(f'EOS={eos}: {size} terminal strings, 7 strict budgets and fixed fresh bonus TV=0; biased drop/fresh TV={wrong}')
    budget_witness()
    print('OK: all exact finite assertions passed')


if __name__ == '__main__':
    main()
