import hashlib
import json
from pathlib import Path
import runpy
import sys
from itertools import product
from math import isclose


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'simulations'))
s = runpy.run_path(str(HERE / 'schedule_snapshot_v2.py'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def literal_pipeline(ds, ps, gs, h, v):
    stages = [[], [], []]
    for j, (d, p, g) in enumerate(zip(ds, ps, gs)):
        def finish(stage, i):
            return stages[stage][i][1] if i >= 0 else 0
        r = max(finish(0, j - 1), finish(1, j - h))
        stages[0].append((r, r + d))
        t = max(r + d, finish(1, j - 1), finish(2, j - v))
        stages[1].append((t, t + p))
        k = max(t + p, finish(2, j - 1))
        stages[2].append((k, k + g))
    return stages


def ideal_deadlines(idle, work):
    credit = wait = pref_i = pref_d = max_gap = 0
    for i, d in zip(idle, work):
        credit += i
        wait += max(0, d - credit)
        credit = max(0, credit - d)
        pref_i += i
        pref_d += d
        max_gap = max(max_gap, pref_d - pref_i)
    assert wait == max_gap


def credit_path(edges, cap):
    t = x = waits = 0.
    for j, edge in enumerate(edges):
        c, q, i1, i2, idle = (edge[k] for k in ('c', 'q', 'i1', 'i2', 'I'))
        C = cap(j) if callable(cap) else cap
        y = t - x
        m = max(q-i1, 2*q-i2)
        w = max(0, m-x)
        nt, nx = t+c+w, min(C, x+idle-2*q+w)
        assert nx >= -1e-9 and isclose(nt, c+max(t, y+m), abs_tol=1e-9)
        assert isclose(nt-nx, max(nt-C, y+c+2*q-idle), abs_tol=1e-9)
        t, x = nt, nx
        waits += w
    return t, waits


def main():
    for seq in product((1, 2), repeat=9):
        ds, ps, gs = seq[:3], seq[3:6], seq[6:]
        for h, v in product((1, 2), repeat=2):
            stages = literal_pipeline(ds, ps, gs, h, v)
            end, gaps = s['pipeline'](ds, ps, gs, h, v)
            assert end == stages[2][-1][1] and sum(gaps) == end - sum(ds)
    for seq in product((0, 1, 2), repeat=6):
        ideal_deadlines(seq[:3], seq[3:])
    n = 131072
    base = dict(N=n, B=4096, G=4096)
    grouped = base | dict(G=16384)
    wide = grouped | dict(B=8192)
    cap = grouped | dict(N=262144)
    configs = {
        'base': base, 'grouped': grouped, 'wide': wide,
        'wide_hc_copy': wide | dict(duplicate=True),
        'base_no_fill': base | dict(fill=False), 'grouped_no_fill': grouped | dict(fill=False),
        'wide_rectangle': wide | dict(shape='rectangle'),
        'grouped_io': grouped | dict(profile='io'), 'base_io': base | dict(profile='io'),
        'grouped_256k': cap, 'grouped_256k_ratio': cap | dict(kvfit=True),
        'small_front': dict(N=4096, G=32, B=32, U=32),
    }
    keys = ('N', 'B', 'G', 'U', 'profile', 'ppfit', 'fit', 'ppVRAM', 'ppRAM', 'switchRAM',
            'dVRAM', 'dRAM', 'raw_s', 'ple_s', 'ple_wait', 'hide', 'disk_s', 'gpu_s',
            'h2d_s', 'd2h_s', 'tax_s', 'expert_GB', 'weightH2D_GB', 'rows', 'task')
    ss = {name: {k: r[k] for k in keys} for name, kw in configs.items()
          for r in [s['case'](**kw)]}
    assert ss['wide']['fit'] and not ss['wide_hc_copy']['ppfit']
    assert isclose(ss['grouped_no_fill']['raw_s'] - ss['grouped']['raw_s'], ss['grouped']['hide'])
    b, g, w = (ss[x] for x in ('base', 'grouped', 'wide'))
    diff = g['raw_s'] - b['raw_s']
    tax_diff = g['tax_s'] - b['tax_s']
    zero_tax_diff = diff - tax_diff
    assert diff < 0 < zero_tax_diff
    # 正版本固定参数只有税率改变；对照直接运行与代数差分。
    mid = s['PROF']['mid']
    s['PROF']['zero_tax'] = mid[:5] + (0,) + mid[6:]
    bz, gz = (s['case'](**x, profile='zero_tax')['raw_s'] for x in (base, grouped))
    assert isclose(gz - bz, zero_tax_diff, abs_tol=1e-8)
    q = ss['grouped']['ple_s'] / (2*(n//grouped['G']))
    edges = [s['case'](**grouped, fragment=p) for p in range(0, n, grouped['G'])]
    dp_time, dp_wait = credit_path(edges, 2*q)
    assert isclose(dp_wait, g['ple_wait'], abs_tol=1e-8)
    assert isclose(dp_time-sum(e['c'] for e in edges), dp_wait, abs_tol=1e-8)
    toy_edges = [dict(c=5,q=1,i1=0,i2=0,I=4)] + [dict(c=1,q=1,i1=0,i2=0,I=0)]*2
    unlimited_credit, one_group_credit = credit_path(toy_edges, 4), credit_path(toy_edges, 2)
    assert unlimited_credit == (9, 2) and one_group_credit == (11, 4)
    gb, gi = 10**9, 2**30
    extra_h2d = n // grouped['G'] * (grouped['G'] - grouped['B']) * 81936
    dependencies = [ROOT / 'simulations' / name for name in ('model.py', 'profile.json')]
    dependencies += sorted(p for tag in ('u', 'm') for p in (ROOT / 'data').glob(f'{tag}[1-5].json'))
    dependencies += [ROOT / 'data' / f'{tag}-layout.json' for tag in ('u', 'm')]
    results = {
        '复算输入_SHA256': {p.relative_to(ROOT).as_posix(): digest(p) for p in
                            [HERE / name for name in ('schedule_snapshot.py','chapter26_snapshot.md',
                             'schedule_snapshot_v2.py','chapter26_snapshot_v2.md')] + dependencies},
        '可变分组对照': {'固定G的边数': len(edges), 'DP前半_s': dp_time, 'DP表等待_s': dp_wait,
                       'case表等待_s': g['ple_wait'], '三组反例的边': toy_edges,
                       '流体C4的总耗时和等待_s': unlimited_credit,
                       '只允许看下一组C2的总耗时和等待_s': one_group_credit},
        '固定顺序管线_正整数用例数': 2048,
        '等包三包每段1秒_按H和V': {f'{h},{v}': s['pipeline']([1]*3, [1]*3, [1]*3, h, v)[0]
                                for h, v in product((1, 2), repeat=2)},
        '理想可切分截止公式_穷举用例数': 729,
        '有限预读反例': {'基准盘空闲': [0, 2], '专家占用': [2, 3], '表工作释放时刻': 2,
                        '到期': 3, '表服务秒数': 2, '错误套用全就绪前缀缺口_s': 0,
                        '冻结基准真正附加等待_s': 2},
        '逐窗整请求反例': {'两个空窗各_s': 0.0015, '不可切分请求_s': 0.002,
                            '流体解误计隐藏_s': 0.002, '实际隐藏_s': 0},
        '128K闭包行数': {'矩形完整': 51200, '三角完整': sum([134 + 127*(18-j) for j in range(19)] + [1]),
                        '三角raw': sum(134 + 127*(19-j) for j in range(20)), 'X0宽': 134 + 127*19,
                        '层20未收费的C1投影行': [n-2547, n-2420],
                        '上述左闭右开区间的行数': 2547-2420},
        '脚本情景': ss,
        '结论差分': {'G16384减G4096_原模型_s': diff, 'G16384减G4096_仅去重叠折损_s': zero_tax_diff,
                     '去重叠折损_两次直接计算_s': [bz, gz], '组复用折损率盈亏线': .35*zero_tax_diff/-tax_diff,
                     '宽批只比窄批快_s': g['raw_s']-w['raw_s'],
                     '宽批剩余显存_MiB': (4.95 - w['ppVRAM'])*1024,
                     '整批F32_Engram展开_MiB': 4*256*24*8192/2**20,
                     '双份S前层bank新增_GiB': 384*6912000/gi,
                     '双份S前层bank_合计主存_GiB': g['ppRAM']+384*6912000/gi,
                     '先存后投影_最低HC_H2D_B': extra_h2d,
                     '先存后投影_最低HC_H2D_s': extra_h2d/(12.4*gb),
                     '表读取期望物理GB': n*48*4224*.85/gb,
                     '宽批按实际HC副本节省量_GiB': ss['wide_hc_copy']['ppVRAM']-w['ppVRAM'],
                     '窄前批每包的虚构平均派发数': 6*32/384,
                     '回退算术见证': [sum([2, 8])/2, sum([4, 6])/2, sum([2, 20])/2, sum([4, 20])/2]},
    }
    (HERE / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('OK: 2048 pipelines, 729 deadline cases, 12 scheduling scenarios, 2 tax checks, 8 fixed-G edges and variable-lookahead witness')


if __name__ == '__main__':
    main()
