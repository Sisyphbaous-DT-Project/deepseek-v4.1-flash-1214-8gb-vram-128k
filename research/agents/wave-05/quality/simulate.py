"""Enumerate a synthetic quality envelope with measured layout byte coefficients."""
import csv
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
MB = 10**6
RANGES = ((0, 10), (10, 20), (20, 30), (30, 40))
TAGS = ("u", "m", "q", "a", "std", "gs")
HOT = (0, 4, 8)
DISK_CAP = 9000 * MB
MEM_CAP = 3200 * MB
ANCHOR_MB = 300
KV_MB = ((400, 1100), (230, 780))
# Sensitivities, margin radii, quantization/dropped-expert errors, KV traffic,
# and hit rates are all fictional. Errors are integer milli-logit envelopes.
SCENARIOS = {
    "short": ((12, 8, 8, 4), 42, (1, 1, 3), ((2, 5), (1, 3)),
              ((0, 300, 470), (0, 240, 390), (0, 100, 190), (0, 70, 140))),
    "long": ((30, 24, 36, 8), 66, (23, 17, 9), ((35, 90), (16, 42)),
             ((0, 90, 140), (0, 85, 160), (0, 350, 530), (0, 180, 290))),
    "tool": ((8, 17, 11, 25), 54, (7, 9, 10), ((18, 42), (12, 31)),
             ((0, 140, 220), (0, 205, 290), (0, 100, 210), (0, 380, 500))),
}


def read_layouts():
    groups, inventory = {}, {}
    for tag in TAGS:
        with (HERE.parents[2] / "data" / f"{tag}-layers.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["layer"]) for r in rows] == list(range(40))
        e = [int(r["expert"]) for r in rows]
        assert all(v == sum(int(r[k]) for k in ("gate", "up", "down"))
                   and 6 * v == int(r["token"]) for r, v in zip(rows, e))
        groups[tag] = tuple(sum(e[start:end]) for start, end in RANGES)
        inventory[tag] = {"route_bytes": sum(e) * 384, "cold_decode_bytes": sum(e) * 6}
    return groups, inventory


def metrics(case, s):
    m, hot, (hist, index), tail5, b, _, _ = case
    weights, cap, (hist_loss, index_loss, skip_loss), kv_io, h = s
    err = sum(w for w, bit in zip(weights, m) if not bit)
    err += (1 - hist) * hist_loss + (1 - index) * index_loss + tail5 * skip_loss
    # Traffic in units of 1/1000 byte. The hit rate refers to remaining requests
    # and excludes the intentionally dropped expert. Neither term is latency.
    traffic = sum((6 - (i == 3) * tail5) * b[i] * (1000 - h[i][hot[i]])
                  for i in range(4)) + MB * 1000 * (kv_io[0][hist] + kv_io[1][index])
    return err, cap, traffic


def candidates(groups):
    for m, hot, kv, tail5 in product(product(range(2), repeat=4), product(range(3), repeat=4),
                                      product(range(2), repeat=2), range(2)):
        b = tuple(groups["m" if bit else "u"][i] for i, bit in enumerate(m))
        disk = 384 * sum(x - y for x, y in zip(b, groups["u"]))
        mem = sum(HOT[j] * v for v, j in zip(b, hot)) + MB * (
            ANCHOR_MB + KV_MB[0][kv[0]] + KV_MB[1][kv[1]])
        yield m, hot, kv, tail5, b, disk, mem


def solve(cases, baseline, select=lambda c: True, long_cap=None):
    count = dict(resource=0, certified=0)
    winner = None
    for c in filter(select, cases):
        m, hot, kv, tail5, _, disk, mem = c
        if disk > DISK_CAP or mem > MEM_CAP:
            continue
        count["resource"] += 1
        v = {}
        for name, s in SCENARIOS.items():
            err, cap, traffic = metrics(c, s)
            if name == "long" and long_cap is not None:
                cap = long_cap
            v[name] = err, cap, traffic
        if any(err >= cap for err, cap, _ in v.values()):
            continue
        count["certified"] += 1
        ratios = {k: Fraction(v[k][2], baseline[k]) for k in v}
        score = max(ratios.values())
        key = (score, disk, mem, m, hot, kv, tail5)
        if winner is None or key < winner[0]:
            winner = key, {
                "m_groups": [i for i, bit in enumerate(m) if bit],
                "hot_per_layer_by_group": [HOT[j] for j in hot],
                "old_shared_high": bool(kv[0]), "old_index_high": bool(kv[1]),
                "last_group_top5": bool(tail5),
                "extra_route_inventory_bytes": disk, "memory_bytes": mem,
                "worst_ratio": float(score),
                "scenarios": {k: {"error_milli": err, "strict_cap_milli": cap,
                                  "traffic_MB_per_step": t / (1000 * MB),
                                  "traffic_ratio": float(ratios[k])}
                              for k, (err, cap, t) in v.items()},
            }
    return count | {"best": None if winner is None else winner[1]}


def witnesses():
    a, t = 1e-4, 10000
    kl = 2 * a * math.tanh(a)
    s = (0.01, 0.0)
    bias = (0.0, 0.02)
    choose = lambda x: max(range(len(x)), key=lambda j: x[j])
    before, after = choose(s), choose(tuple(x + y for x, y in zip(s, bias)))
    assert before != after and 0 < kl < 3e-8
    assert sum((1, -1)) == 0 and max(abs(1), abs(-1)) > 0.5
    omitted_mass = 1 / (1 + math.exp(-10))
    assert 2 * omitted_mass > 1.999
    robust_gain = [min(pair) for pair in ((0, 0), (1, 0), (0, 1), (1, 1))]
    assert robust_gain[3] - robust_gain[1] > robust_gain[2] - robust_gain[0]
    return {
        "near_tie": {"two_logits_each": [a, -a], "swap_argmax": True,
                     "kl_nats": kl, "teacher_forced_steps": t, "mean_kl_nats": kl / t},
        "cache_bias": {"scores": s, "bias": bias, "expert_before": before,
                       "expert_after": after, "output_absolute_change": 2},
        "omission": {"retained_score": 0, "omitted_score": 10, "reference_mass_omitted": omitted_mass,
                     "attention_output_absolute_change": 2 * omitted_mass},
        "endpoint_cancellation": {"all_m": 0, "all_s": 0, "hybrid_group_0_s": 1,
                                  "hybrid_group_1_s": -1},
        "robust_gain_empty_a_b_ab": robust_gain,
    }


def main():
    groups, inventory = read_layouts()
    cases = list(candidates(groups))
    anchor = next(c for c in cases if c[:4] == ((0,) * 4, (0,) * 4, (1, 1), 0))
    baseline = {k: metrics(anchor, s)[2] for k, s in SCENARIOS.items()}
    results = {
        "joint": solve(cases, baseline),
        "both_old_high_full6": solve(cases, baseline, lambda c: c[2] == (1, 1) and c[3] == 0),
        "last_group_top5": solve(cases, baseline, lambda c: c[3] == 1),
        "no_hot_cache": solve(cases, baseline, lambda c: not any(c[1])),
        "front_m_only": solve(cases, baseline, lambda c: c[0] == (1, 1, 0, 0)),
        "back_m_only": solve(cases, baseline, lambda c: c[0] == (0, 0, 1, 1)),
        "cache_only_all_s": solve(cases, baseline, lambda c: not any(c[0]) and c[2] == (1, 1) and c[3] == 0),
        "long_strict_35_milli": solve(cases, baseline, long_cap=35),
    }
    assert len(cases) == 10368
    assert results["joint"]["certified"] and not results["long_strict_35_milli"]["certified"]
    assert results["joint"]["best"]["worst_ratio"] <= results["both_old_high_full6"]["best"]["worst_ratio"]
    result = {
        "scope": "Synthetic envelopes, hit rates, capacities and KV traffic; only routed layout bytes are from CSV.",
        "layout_inventory": inventory, "layer_ranges_stop_exclusive": RANGES,
        "m_minus_s_cold_bytes_per_group": [6 * (b - a) for a, b in zip(groups["u"], groups["m"])],
        "extra_route_disk_cap_bytes": DISK_CAP, "mem_cap_bytes": MEM_CAP,
        "all_s_cold_full6_high_old_baseline_MB": {k: t / (1000 * MB) for k, t in baseline.items()},
        "enumerated": len(cases), "policies": results, "counterexamples": witnesses(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
