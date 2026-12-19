"""Finite integer/rational certificate checks; no model or external packages."""

import argparse
import heapq
import json
import random
import struct
from fractions import Fraction
from math import isqrt
from pathlib import Path


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def score(qs, ws, key):
    return sum(w * max(0, dot(q, key)) for q, w in zip(qs, ws))


def box(keys):
    return tuple((min(col), max(col)) for col in zip(*keys))


def box_dots(q, bounds):
    lo = hi = 0
    for a, (x, y) in zip(q, bounds):
        lo += a * (x if a >= 0 else y)
        hi += a * (y if a >= 0 else x)
    return lo, hi


def upper(limits, weights):
    return sum(w * max(0, hi if w >= 0 else lo)
               for (lo, hi), w in zip(limits, weights))


def ceil_sqrt(n):
    r = isqrt(n)
    return r + (r * r < n)


def partition(qs, ws, key, keep):
    key_sq = dot(key, key)
    limits = []
    for h, q in enumerate(qs):
        if h in keep:
            z = dot(q, key)
            limits.append((z, z))
        else:
            r = ceil_sqrt(dot(q, q) * key_sq)
            limits.append((-r, r))
    return upper(limits, ws)


def exhaustive(keys, qs, ws, visible, k):
    return sorted(sorted(range(visible), key=lambda i: (-score(qs, ws, keys[i]), i))[:k])


def select(keys, qs, ws, visible, k, block, seed_side, use_partition=False):
    if visible <= k:
        return list(range(visible)), {"full": 0, "block_pruned": 0, "key_pruned": 0}
    heap = []
    seen = set()
    counts = {"full": 0, "block_pruned": 0, "key_pruned": 0}

    def full(i):
        pair = (score(qs, ws, keys[i]), -i)
        counts["full"] += 1
        if len(heap) < k:
            heapq.heappush(heap, pair)
        elif pair > heap[0]:
            heapq.heapreplace(heap, pair)
        seen.add(i)

    keep = set(sorted(range(len(ws)), key=lambda h: (ws[h] > 0, abs(ws[h])),
                      reverse=True)[:len(ws) // 2])
    for i in (range(k) if seed_side == "first" else range(visible - k, visible)):
        full(i)
    for start in range(0, visible, block):
        stop = min(start + block, visible)
        todo = [i for i in range(start, stop) if i not in seen]
        if not todo:
            continue
        # The summary can cover an immutable full block even across the causal tail.
        bounds = box(keys[start:start + block])
        ub = upper([box_dots(q, bounds) for q in qs], ws)
        if (ub, -todo[0]) <= heap[0]:
            counts["block_pruned"] += len(todo)
            continue
        for i in todo:
            if use_partition and (partition(qs, ws, keys[i], keep), -i) <= heap[0]:
                counts["key_pruned"] += 1
            else:
                full(i)
    assert sum(counts.values()) == visible
    return sorted(-neg_i for _, neg_i in heap), counts


def walsh(i, d):
    return tuple(1 - 2 * ((i & j).bit_count() % 2) for j in range(d))


def neg(k):
    return tuple(-x for x in k)


def high_dimensional():
    d, h, k, b, n_blocks = 128, 32, 512, 16, 64
    qs = [walsh(i, d) for i in range(h)]
    ws = [(-1) ** i for i in range(h)]
    r = random.Random(1214)
    blocks = [[x for j in r.sample(range(h, d), b // 2) for x in (walsh(j, d), neg(walsh(j, d)))]
              for _ in range(n_blocks)]
    seed = (-1,) + qs[0][1:]
    tau = score(qs, ws, seed)
    assert tau == d - 2
    keys = [x for blk in blocks for x in blk] + [seed] * k
    bounds = box(blocks[0])
    assert all(box(blk) == bounds for blk in blocks)
    assert all(score(qs, ws, x) == 0 and dot(x, x) == d for blk in blocks for x in blk)
    assert all(sum(col) == 0 for blk in blocks for col in zip(*blk))
    b_ub = upper([box_dots(q, bounds) for q in qs], ws)
    ball_ub = upper([(-d, d)] * h, ws)
    chord_intercept = sum(w * d // 2 for w in ws if w > 0)
    assert b_ub == ball_ub == 2048 and chord_intercept > tau
    mutant = [qs[0], neg(qs[0])] + blocks[0][2:]
    assert box(mutant) == bounds and all(sum(col) == 0 for col in zip(*mutant))
    assert all(dot(x, x) == d for x in mutant) and score(qs, ws, mutant[0]) > tau
    ids, hard = select(keys, qs, ws, len(keys), k, b, "last")
    assert ids == exhaustive(keys, qs, ws, len(keys), k) and hard["full"] == len(keys)
    replaced = mutant + keys[b:]
    assert 0 in exhaustive(replaced, qs, ws, len(keys), k) and 0 not in ids
    clustered = [blocks[0][0]] * (n_blocks * b) + [seed] * k
    ids, easy = select(clustered, qs, ws, len(clustered), k, b, "last")
    assert ids == exhaustive(clustered, qs, ws, len(clustered), k) and easy["full"] == k
    q, k0, k1 = (1,) * d, (1,) * (d - 1) + (-1,), (1,) * d
    assert k0[:-1] == k1[:-1] and dot(k0, k0) == dot(k1, k1)
    wtrap, qtrap = (1, -1), (q, neg(q))
    trap_limits = [box_dots(a, box([q, neg(q)])) for a in qtrap]
    naive = sum(w * max(0, hi) for (_, hi), w in zip(trap_limits, wtrap))
    assert naive == 0 < 64 < score(qtrap, wtrap, q)
    return {"d": d, "heads": h, "k": k, "block_size": b, "n_nonseed_blocks": n_blocks,
            "threshold": tau, "bad_true_max": 0, "box_upper": b_ub, "ball_upper": ball_ub,
            "chord_lower_bound_on_upper": chord_intercept,
            "orthogonal_omitted_positive_ge_one_norm_allowance_min": d,
            "same_summary_mutant_max": score(qs, ws, mutant[0]), "dispersed_counts": hard,
            "clustered_counts": easy, "same_127_coordinates_and_norm_scores": [dot(q, k0), dot(q, k1)],
            "signed_max_endpoint_wrong_upper": naive, "signed_correct_upper": upper(trap_limits, wtrap)}


def bf16(x):
    bits, = struct.unpack(">I", struct.pack(">f", float(x)))
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def rounding_and_ties():
    raw = [Fraction(1023, 8), Fraction(128)]
    rounded = [bf16(v) for v in raw]
    assert raw[0] < raw[1] and rounded[0] == rounded[1] == 128
    assert raw[0] < rounded[1]  # Unpadded real bound would reject the baseline's tie winner.
    seed_pair, candidate_pair = (rounded[1], -1), (rounded[0], 0)
    assert candidate_pair > seed_pair and not (rounded[0] < rounded[1])
    qs, ws, keys = [(1, -1)], [1], [(1, 1)] * 35 + [(9, -9)]
    ids, counts = select(keys, qs, ws, 35, 5, 8, "last", True)
    assert ids == list(range(5)) and 35 not in ids and counts["full"] < 35
    return {"before_output_rounding": [str(x) for x in raw], "bf16_scores": rounded,
            "tie_winner_by_absolute_id": 0, "tie_and_causal_visible": 35, "tie_and_causal_counts": counts}


def cross_checks():
    r = random.Random(20261214)
    n_rank = n_upper = n_guard = 0
    for case in range(120):
        d, h = ((128, 32) if case % 5 == 0 else (12, 6))
        keys = [tuple(r.randrange(-2, 3) for _ in range(d)) for _ in range(29)]
        qs = [tuple(r.randrange(-2, 3) for _ in range(d)) for _ in range(h)]
        ws = [r.randrange(-3, 4) for _ in range(h)]
        for i in range(0, 29, 5):
            blk = keys[i:i + 5]
            u = upper([box_dots(q, box(blk)) for q in qs], ws)
            for key in blk:
                s = score(qs, ws, key)
                assert s <= min(u, partition(qs, ws, key, set(range(0, h, 2))))
                n_upper += 1
        k, block = r.randrange(1, 10), r.randrange(2, 9)
        for visible in (r.randrange(30), r.randrange(k + 1, 30), 29):
            want = exhaustive(keys, qs, ws, visible, k)
            for seed_side in ("first", "last"):
                got, _ = select(keys, qs, ws, visible, k, block, seed_side, True)
                assert got == want
                n_rank += 1
        kt = keys[case % 29]
        kref = [x + r.choice((-1, 0, 1)) for x in kt]
        qref = [[a + r.choice((-1, 0, 1)) for a in q] for q in qs]
        wref = [w + r.choice((-1, 0, 1)) for w in ws]
        certified = score(qs, ws, kt)
        for q, w in zip(qs, ws):
            eta = sum(abs(a) + abs(b) + 1 for a, b in zip(q, kt))
            certified += abs(w) * eta + max(0, dot(q, kt) + eta)
        assert score(qref, wref, kref) <= certified
        n_guard += 1
    return {"rank_matches": n_rank, "upper_bound_checks": n_upper, "perturbation_checks": n_guard}


def economy():
    n, h, d = 131072, 32, 128
    causal = n * n // 4
    assert causal == sum((p + 1) // 2 for p in range(n))
    s, gs, g, beta, o = map(Fraction, (".02", "1.25", "1.25", ".08", ".04"))
    return {"n": n, "causal_pairs_per_source": causal, "causal_pairs_three": 3 * causal,
            "full_rectangle_pairs_three": 3 * n * (n // 2), "causal_dot_mac_three": 3 * causal * h * d,
            "box_bytes_to_dense_k_bytes_by_m": {m: round(512 / (68 * m), 6) for m in (8, 32, 64)},
            "minimum_effective_rejection_for_speedup": {str(x): round(float(1 - (1 / x - s * gs - (1 - s) * beta - o) / ((1 - s) * g)), 6)
                                                       for x in (Fraction(1), Fraction(3, 2), Fraction(2))},
            "iid_example_p_0_9_all_16_reject": round(.9 ** 16, 6)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = {"cross_checks": cross_checks(), "high_dimensional": high_dimensional(),
              "rounding_and_ties": rounding_and_ties(), "economy": economy()}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    path = Path(__file__).with_name("results.json")
    if args.write:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        assert path.read_bytes() == text.encode("utf-8"), "archived result differs"
    print(text, end="")
