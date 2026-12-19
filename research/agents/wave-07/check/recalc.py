"""只复算合成服务时间、覆盖计数与 Qwen4 文本存档。"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path
import json
import sys


def legal_orders(m):
    for positions in combinations(range(2 * m), m):
        if all(j <= 2 * i for i, j in enumerate(positions)):
            yield tuple(int(j not in positions) for j in range(2 * m))


ORDERS = tuple(tuple(legal_orders(m)) for m in range(7))
assert [len(x) for x in ORDERS] == [1, 1, 2, 5, 14, 42, 132]


def run_packets(initial_cpu, jobs):
    disk, cpu = 0, initial_cpu
    for read, work in jobs:
        disk += read
        cpu = max(cpu, disk) + work
    return cpu


def decode_times(a, b, da, db, m):
    c, w = a + b, da + db
    initial = (6 - m) * c
    parts = ((da, a), (db, b))
    whole = run_packets(initial, [(w, c)] * m)
    last = run_packets(initial, [(w, c)] * (m - 1) + list(parts)) if m else initial
    split = min(run_packets(initial, (parts[i] for i in order)) for order in ORDERS[m])
    lower = max(6 * c, m * w + b) if m else initial
    shortcut = max(6 * c, m * w + c) if m else initial
    exact_whole = max([6 * c] + [j * w + (m - j + 1) * c for j in range(1, m + 1)])
    return whole, last, split, lower, shortcut, exact_whole


def decode_check():
    checked = covered = 0
    for a, b, da, db in product(range(1, 5), repeat=4):
        for m in range(7):
            whole, last, split, lower, shortcut, exact = decode_times(a, b, da, db, m)
            assert whole == exact and last >= lower and split >= lower
            checked += 1
            if da + db >= 2 * a + b and db >= a:
                assert last == split == lower and whole == shortcut
                covered += 1
    bounds = decode_times(2, 1, 2, 2, 6), decode_times(2, 1, 4, 1, 6)
    fast_disk = decode_times(2, 2, 1, 1, 6)
    assert bounds[0][1:4] == (26, 25, 25) and bounds[1][1] > bounds[1][3]
    assert fast_disk[:5] == (26, 26, 25, 24, 24)
    return {"参数与缺失数合计": checked, "满足下界取等条件": covered,
            "列序": ["整包递推", "仅拆末包", "全拆最优", "下界", "原整包捷径", "整包闭式"],
            "仅不满足读取时长条件": bounds[0], "仅不满足末段时长条件": bounds[1],
            "快盘反例（两倍单位）": fast_disk}


def expectation_band(cost, mu):
    indices = range(len(cost))
    values = [cost[i] for i in indices if i == mu]
    values += [F((j - mu) * cost[i] + (mu - i) * cost[j], j - i)
               for i, j in combinations(indices, 2) if i < mu < j]
    return min(values), max(values)


def mean_check():
    a = [decode_times(1, 1, 5, 1, m)[1] for m in range(7)]
    b = [decode_times(1, 1, 2, 1, m)[1] for m in range(7)]
    total = tuple(map(sum, zip(a, b)))
    band = expectation_band(total, 3)
    levels = [[a[i] + b[j] for i, j in product(range(7), repeat=2) if i + j == n] for n in range(13)]
    global_lo = expectation_band(list(map(min, levels)), 6)[0]
    global_hi = expectation_band(list(map(max, levels)), 6)[1]
    iid = F(sum(comb(6, i) * c for i, c in enumerate(total)), 64)
    tail = expectation_band([int(i >= 4) for i in range(7)], 3)
    assert band == (31, 40) and (global_lo, global_hi) == (26, 49)
    assert iid == F(2071, 64) and tail == (0, F(3, 4))
    return {"层成本": [a, b], "共享边际时延界": list(map(str, band)),
            "仅全局均值时延界": [int(global_lo), int(global_hi)], "独立同分布时延": str(iid),
            "概率（缺失数至少4）": list(map(str, tail))}


def warm(g, up, slots, resident):
    done = {}
    previous_upload = ('开始', -1)
    done[previous_upload] = 0
    for i, work in enumerate(g):
        dependencies = [done.get(('计算', i - 1), 0)]
        if i not in resident:
            upload = ('上传', i)
            done[upload] = max(done[previous_upload], done.get(('计算', i - slots), 0)) + up
            previous_upload = upload
            dependencies.append(done[upload])
        done[('计算', i)] = max(dependencies) + work
    return done['计算', len(g) - 1]


def warm_check():
    checked = 0
    for n in range(1, 6):
        for g in product(range(1, 4), repeat=n):
            for mask in range(1 << n):
                resident = {i for i in range(n) if mask & (1 << i)}
                for slots in (2, 3):
                    assert warm(g, 1, slots, resident) == sum(g) + int(0 not in resident)
                    checked += 1
    short = warm((F(3, 4), 1, F(5, 4)), 1, 2, {0})
    single = warm((2, 2), 1, 1, {0})
    wall = [warm((10, 10), 2, 2, {i}) for i in range(2)]
    windows = [5 * ((v - 1) // 10) for v in wall]
    deadline = [v + max(0, 10 - q) for v, q in zip(wall, windows)]
    assert (short, single, wall, windows, deadline) == (F(13, 4), 5, [20, 22], [5, 10], [25, 22])
    return {"满计算枚举数": checked, "仅平均计算充分反例": str(short), "单缓冲反例": single,
            "首包或尾包驻留": {"组时延": wall, "量化空窗": windows, "含到期等待的时延": deadline}}


def min_regret(widths, k):
    buckets = Counter(tuple(int(j % f == 0) for f in widths) for j in range(48))
    oracle = tuple(min(k, (47 // f) + 1) for f in widths)
    states = {(0, (0,) * len(widths))}
    for bits, count in buckets.items():
        states = {(n + x, tuple(v + x * b for v, b in zip(y, bits)))
                  for n, y in states for x in range(min(count, k - n) + 1)}
    return min(max(a - b for a, b in zip(oracle, y)) for n, y in states if n == k)


def fence_check():
    widths = (2, 3, 4, 6, 8, 12)
    witness = (0, 6, 8, 12, 16, 18, 24, 36)
    coverage = tuple(sum(j % f == 0 for j in witness) for f in widths)
    minima = [min_regret(widths, k) for k in (4, 8, 12)]
    extended = min_regret(widths + (5,), 8)
    assert coverage == (8, 6, 6, 6, 4, 4) and minima == [1, 2, 4] and extended > 2
    return {"同步点间隔": widths, "包数": [4, 8, 12], "最小最坏遗憾": minima,
            "八包见证": witness, "见证覆盖": coverage, "加上间隔5后的八包最坏遗憾": extended}


def historical_check():
    repo = Path(__file__).resolve().parents[3]
    archive = repo / 'references/qwen4/results/cross-chunk-kv-residency/artifact'
    rows = [json.loads(x, parse_float=F) for x in (archive / 'ablation.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows) == 12 and sum(r['retrieval_correct'] for r in rows) == sum(r['retrieval_total'] for r in rows) == 36
    out = []
    for size, pair in product(('65536', '262144', '524288'), 'AB'):
        a, b = sorted((r for r in rows if r['case'] == size and r['pair'] == pair), key=lambda r: r['reuse'])
        assert not a['reuse'] and b['reuse'] and a['cached_tokens'] == b['cached_tokens'] == 0
        assert all(a[k] == b[k] for k in ('prompt_sha256', 'new_tokens', 'output_tokens', 'schedule', 'sub_chunk'))
        u, v = (r['prefix'][0] for r in (a, b))
        assert u['stages'] == v['stages'] + v['reuses'] and u['reuses'] == 0
        assert all(x['payload_bytes'] == x['pages'] * x['page_size'] * 1056 for x in (u, v))
        saved = u['payload_bytes'] - v['payload_bytes']
        nominal = F(saved, 13_300_000_000)
        t0, t1 = (r['prefill_ms'] / 1000 for r in (a, b))
        out.append({"档位": int(size), "配对": pair, "调用次数": [u['stages'], v['stages']],
                    "历史前缀字节": [u['payload_bytes'], v['payload_bytes']],
                    "减量百分比": round(float(F(100 * saved, u['payload_bytes'])), 6),
                    "节省秒（存档）": round(float(t0 - t1), 6), "名义纯传输秒": round(float(nominal), 6),
                    "等输入吞吐变化百分比": round(float(100 * (t0 / t1 - 1)), 6),
                    "PCIe探针GB每秒": [float(r['pcie_gbs']) for r in (a, b)],
                    "输出哈希相同": a['output_sha256'] == b['output_sha256']})
    assert sum(x['输出哈希相同'] for x in out) == 3
    parity_last = (archive / 'stage-parity.log').read_text(encoding='utf8').splitlines()[-1]
    assert '9601152 valid bytes, 0 failed array checks' in parity_last
    return {"样本": out, "检索命中": [36, 36], "输出哈希相同": [3, 6], "局部字节校验": [9601152, 0]}


if __name__ == '__main__':
    result = {"拆末包": decode_check(), "均值包络": mean_check(), "驻留": warm_check(),
              "同步点遗憾": fence_check(), "Qwen4存档": historical_check()}
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if sys.argv[1:] == ['--save']:
        with Path(__file__).with_name('results.json').open('x', encoding='utf8', newline='\n') as f:
            f.write(text)
    elif not sys.argv[1:]:
        print(text, end='')
    else:
        raise SystemExit('用法：recalc.py [--save]')
