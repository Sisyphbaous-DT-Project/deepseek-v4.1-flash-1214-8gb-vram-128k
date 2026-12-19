"""离线算术复核。默认独立跑合成例；--legacy 另比对项目纯 Python 数值代理。"""
import argparse
import ast
import csv
import hashlib
import itertools as it
import json
import math
import random
import sys
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
END = None


@dataclass(frozen=True)
class Edge:
    name: str
    g: int
    c: int | F
    q: int | F
    i1: int | F
    i2: int | F
    idle: int | F


def paths(graph, n, p=0):
    if p == n:
        yield ()
    for e in graph.get(p, ()):
        for rest in paths(graph, n, p + e.g):
            yield (e,) + rest


def replay(path, cap, next_only=False):
    t = x = wait = 0
    for k, e in enumerate(path):
        prev = 0
        for d in (e.i1, e.i2):
            got = x + d - prev
            wait += max(0, e.q - got)
            t += max(0, e.q - got)
            x = max(0, got - e.q)
            prev = d
        if next_only:
            bound = min(cap, 2 * path[k + 1].q) if k + 1 < len(path) else 0
        else:
            bound = cap
        x = min(bound, x + e.idle - prev)
        t += e.c
    return t, wait, x


def exact_dp(graph, n, cap, next_only=False, first_only=False):
    # 在组开始时承诺本组；下一组承诺与边界裁剪在本次转移一并确定。
    if next_only:
        states = {(0, e): [(0, 0, ())] for e in graph[0]}
    else:
        states = {(0, END): [(0, 0, ())]}
    kept = 0
    for p in range(n):
        keys = [(p, e) for e in graph.get(p, ())] if next_only else [(p, END)]
        for key in keys:
            last_y = math.inf
            for t, y, route in sorted(states.pop(key, ())):
                if y >= last_y:
                    continue
                last_y = y
                kept += 1
                choices = (key[1],) if next_only else graph.get(p, ())
                for e in choices:
                    dest = p + e.g
                    options = graph.get(dest, ()) if next_only and dest < n else (END,)
                    for nxt in options:
                        bound = (min(cap, 2 * nxt.q) if nxt else 0) if next_only else cap
                        nt = e.c + max(t, y + max(e.q - e.i1, 2 * e.q - e.i2))
                        ny = max(nt - bound, y + e.c + 2 * e.q - e.idle)
                        states.setdefault((dest, nxt), []).append((nt, ny, route + (e.name,)))
                if first_only:
                    break
    best, _, route = min(states[n, END])
    return best, route, kept


def slot_oracle(path, cap, next_only=False):
    # 整数格点枚举：每槽选择空闲或任意合资格表，允许乱序；只保留相同库存下的最小等待。
    if not path:
        return 0
    work = tuple(e.q for e in path for _ in range(2))
    keep = {(0,) * len(work): 0}
    for k, e in enumerate(path):
        end = 2 * k + 2
        eligible = range(2 * k, min(len(work), end + 2) if next_only else len(work))
        prev = 0
        for when, due in ((e.i1, end - 2), (e.i2, end - 1), (e.idle, None)):
            for _ in range(when - prev):
                nxt = dict(keep)
                for stock, wait in keep.items():
                    for j in eligible:
                        if (due is None and j < end) or (due is not None and j < due):
                            continue
                        if stock[j] == work[j] or (j >= end and sum(stock[end:]) == cap):
                            continue
                        new = stock[:j] + (stock[j] + 1,) + stock[j + 1:]
                        nxt[new] = min(nxt.get(new, math.inf), wait)
                keep = nxt
            if due is not None:
                nxt = {}
                for stock, wait in keep.items():
                    new = stock[:due] + (0,) + stock[due + 1:]
                    nxt[new] = min(nxt.get(new, math.inf), wait + work[due] - stock[due])
                keep = nxt
            prev = when
    return sum(e.c for e in path) + min(keep.values())


def run_small():
    families = [Edge(str(k), 1, 3, q, a, b, c) for k, (q, (a, b, c)) in enumerate(
        it.product((1, 2), it.combinations_with_replacement(range(3), 3)))]
    counts = {'整数逐槽路径与容量': 0, '异质位置DAG': 0, 'DAG枚举路径与窗口': 0}
    for n in (1, 2, 3):
        for path in it.product(families if n < 3 else families[::3], repeat=n):
            for cap in range(5):
                for near in (False, True):
                    assert slot_oracle(path, cap, near) == replay(path, cap, near)[0]
                    counts['整数逐槽路径与容量'] += 1
    rng = random.Random(2606)
    for sample in range(120):
        n = 3 + sample % 3
        graph = {}
        for p in range(n):
            graph[p] = tuple(Edge(f'{p}/{g}/{j}', g, z.c + j, z.q, z.i1, z.i2, z.idle)
                             for g in range(1, min(n - p, 3) + 1)
                             for j in range(2 if g == 1 else 1)
                             for z in (rng.choice(families),))
        every = tuple(paths(graph, n))
        cap = sample % 5
        for near in (False, True):
            truth = min(slot_oracle(path, cap, near) for path in every)
            assert truth == exact_dp(graph, n, cap, near)[0]
            counts['DAG枚举路径与窗口'] += len(every)
        counts['异质位置DAG'] += 1
    return counts


def counterexamples():
    a = Edge('A', 1, 4, 1, 0, 0, 4)
    b = Edge('B', 1, 1, 1, 0, 0, 0)
    c = Edge('C', 1, 1, 1, 0, 0, 0)
    d = Edge('D', 2, 3, 2, 0, 0, 0)
    graph = {0: (a,), 1: (b, d), 2: (c,)}
    flip = {'任意已知未来': exact_dp(graph, 3, 4)[:2], '只看下一组': exact_dp(graph, 3, 4, True)[:2],
            '逐路径': [(tuple(e.name for e in p), slot_oracle(p, 4), slot_oracle(p, 4, True)) for p in paths(graph, 3)]}
    assert flip['任意已知未来'] == (8, ('A', 'B', 'C')) and flip['只看下一组'] == (9, ('A', 'D'))
    a = Edge('慢而多存', 1, 11, 1, 1, 2, 7)
    b = Edge('快而空', 1, 8, 1, 0, 0, 0)
    c = Edge('终段', 1, 1, 2, 0, 0, 0)
    graph = {0: (a, b), 1: (c,)}
    full, greedy = exact_dp(graph, 2, 5)[0], exact_dp(graph, 2, 5, first_only=True)[0]
    assert (full, greedy) == (12, 15)
    old = ('1A', '1B', '14A', '14B')
    new = ('1A', '14A', '1B', '14B')
    both_ready = set(old[:2])
    wrong = len(set(new[:2]) - both_ready)
    assert wrong == 1
    args = ([1, 1, 0], [False, False, True])  # 每秒是否有空档、请求是否释放；随后截止。
    horizon_miss = max(0, 2 - sum(g for g, ok in zip(*args) if ok))
    assert horizon_miss == 2
    n = 12288
    widths = [8192, 2048, 2048]
    cuts = [0] + list(it.accumulate(widths))
    start = n - 2547
    kept = [max(0, r - max(l, start)) for l, r in zip(cuts, cuts[1:])]
    proj = [max(0, min(r, start) - l) for l, r in zip(cuts, cuts[1:])]
    assert sum(kept) == 2547 and sum(proj) == start and kept[-1] == 2048
    # 三层窗宽 4，深层所需 raw 的最早位置为 14；输入位置 8 可经 8→11→14 传递。
    x = [int(p == 8) for p in range(20)]
    def deep_raw(v):
        for _ in range(2):
            v = [sum(v[max(0, p - 3):p + 1]) for p in range(20)]
        return v[14]
    assert (deep_raw(x), deep_raw(x[:8] + [0] + x[9:])) == (1, 0)
    z = 2**53
    assert float(z) + 0.5 == float(z) + 1.0 and F(z) + F(1, 2) < F(z) + 1
    return {'资格改变最优路径': flip, 'Pareto对只留最早': [full, greedy],
            '换序缺件': {'旧前两份': old[:2], '新前两份': new[:2], '额外等待秒': wrong},
            '秒数时距释放': {'全就绪等待': 0, '到t=2才释放的等待': horizon_miss},
            '尾区跨段': {'切点': cuts, '尾区起点': start, '各段保留HC行': kept, '各段单独投影行': proj,
                        '只留末组丢行': sum(kept[:-1]), '删除祖先位置8前后raw[14]': [1, 0]},
            '浮点并列': {'基数': z, '真成本增量': ['1/2', '1'], '浮点成本增量': [0, 0]}}


def trace_case(source, scope):
    tree = ast.parse(source)
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'case')
    fn.name = 'case_tail_trace'
    anchor = next(i for i, node in enumerate(fn.body) if isinstance(node, ast.Assert)
                  and 'head == 2 * count' in ast.unparse(node.test))
    fn.body[anchor:anchor] = ast.parse('pp_seconds, pp_expert = seconds, expert').body
    node = fn.body[-1]
    node.value = ast.Tuple(elts=[node.value, *ast.parse('seconds-pp_seconds, (expert-pp_expert)/GB', mode='eval').body.elts], ctx=ast.Load())
    mod = ast.Module(body=[fn], type_ignores=[])
    opts = dict(scope)
    exec(compile(ast.fix_missing_locations(mod), '<尾段分界仪器>', 'exec'), opts)
    return opts[fn.name]


def legacy_audit(schedule_path, search_source):
    # 以只读源码固定一轮服务估算口径，shape() 读的是 data/*.json 的张量头元数据。
    sr = (ROOT / schedule_path).read_bytes()
    sched = ModuleType('schedule')
    sched.__file__ = str(ROOT / 'theory/schedule.py')
    exec(compile(sr, schedule_path, 'exec'), vars(sched))
    import_scope = sys.modules.get('schedule')
    sys.modules['schedule'] = sched
    prod = ModuleType('dpcheck_search')
    try:
        exec(compile(search_source, 'theory/search.py', 'exec'), vars(prod))
    finally:
        if import_scope is None:
            del sys.modules['schedule']
        else:
            sys.modules['schedule'] = import_scope
    try:
        prod.plan(12288)
    except KeyError as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        return {'边成本来源': schedule_path, '边成本SHA256': hashlib.sha256(sr).hexdigest(),
                '12K入口异常': {'类型': 'KeyError', '参数': err.args, '位置': f'{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}'}}
    trace = trace_case(sr.decode('utf8'), vars(sched))
    direct = b'max(y,t-2*z' in search_source
    def credit_seconds(credit, profile):
        if b'C=2*ple_cost(credit,profile)' in search_source:
            return 2 * sched.ple_cost(credit, profile)
        return 48 * 4224 * .85 / (prod.GB * prod.PROF[profile][4]) * credit
    schema = {'U': 512, 'pack': 8, 'dup': False, 'kvfit': False, 'limit': 15, 'fee': .01}

    def case_graph(n, profile, credit, divide=False):
        cap = F(credit_seconds(credit, profile))
        actions = []
        for b, g in prod.ACTIONS:
            if g > n or (divide and n % g):
                continue
            z = prod.slab(n, 'u', 0, b, g, profile, False, 512, 8, False)
            if z['fit'] and z['ppRAM'] + (credit - g) * 48 * 144 / prod.Gi <= 15:
                actions.append((b, g))
        graph = {}
        for p in range(0, n, 2048):
            edges = []
            for b, g in actions:
                if p + g > n:
                    continue
                z = prod.slab(n, 'u', p, b, g, profile, False, 512, 8, False)
                edges.append(Edge(f'{b}/{g}', g, F(z['c'] + schema['fee']), *map(F, (z['q'], z['i1'], z['i2'], z['I']))))
            graph[p] = tuple(edges)
        return graph, cap, actions

    small = []
    for profile in ('mid', 'high', 'io'):
        for credit in (0, 4096, 16384):
            n = 12288
            tail = prod.suffix(n, 'u', profile, False, 512, 8, False)[0]
            actual = prod.plan(n, profile=profile, credit=credit)
            row = {'profile': profile, 'credit': credit, '原plan秒': actual['ss'], '原plan路径': actual['schedule']}
            for divide in (True, False):
                graph, cap, actions = case_graph(n, profile, credit, divide)
                every = tuple(paths(graph, n))
                best, route = min((replay(p, cap, direct)[0], tuple(e.name for e in p)) for p in every)
                assert best == exact_dp(graph, n, cap, direct)[0]
                row['整除' if divide else '不限整除'] = dict(秒=float(best) + tail, 路径=route, 动作数=len(actions), 枚举路径数=len(every))
                if divide:
                    assert abs(actual['ss'] - (float(best) + tail)) < 1e-9
            small.append(row)
    assert any(row['原plan秒'] - row['不限整除']['秒'] > 1e-6 for row in small)
    try:
        prod.plan(6144)
    except AssertionError as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        assert tb.tb_frame.f_code.co_name == 'case' and tb.tb_frame.f_locals['N'] == 6144
        short = {'异常': 'AssertionError', '位置': f'theory/schedule.py:{tb.tb_lineno}'}
    else:
        raise AssertionError('预期发现 6K 尾段断言')

    profiles = []
    for b, g in ((2048, 2048), (4096, 4096), (4096, 8192), (8192, 32768)):
        out, sec, gb = trace(N=65536, tag='u', B=b, G=g, profile='mid', fill=False)
        tails = prod.suffix(65536, 'u', 'mid', False, 512, 8, False)
        assert abs(sec - tails[0]) < 1e-9 and abs(gb - tails[1]) < 1e-9
        profiles.append({'B': b, 'G': g, '直接边界秒': sec, '直接边界GB': gb, '旧残差秒': tails[0], '旧残差GB': tails[1]})

    n, credit, profile = 131072, 16384, 'high'
    graph, cap, actions = case_graph(n, profile, credit, True)
    tail = prod.suffix(n, 'u', profile, False, 512, 8, False)[0]
    actual = prod.plan(n, profile=profile, credit=credit)
    largest = {'原plan值': actual}
    actual_names = []
    for group in actual['schedule'].split():
        repeat, sizes = group.split('x')
        b, g = map(int, sizes.split('/'))
        actual_names.extend([f'{b*1024}/{g*1024}'] * int(repeat))
    actual_path = []
    p = 0
    for name in actual_names:
        e = next(e for e in graph[p] if e.name == name)
        actual_path.append(e)
        p += e.g
    assert p == n
    for near in (False, True):
        a, route, kept = exact_dp(graph, n, cap, near)
        fixed = []
        for b, g in actions:
            name = f'{b}/{g}'
            path = tuple(next(e for e in graph[p] if e.name == name) for p in range(0, n, g))
            fixed.append((replay(path, cap, near)[0], name))
        base, fixed_name = min(fixed)
        largest['只看下一组' if near else '任意已知未来'] = dict(秒=float(a) + tail, 路径=route, 状态数=kept,
                                                     固定秒=float(base) + tail, 固定动作=fixed_name, 节省秒=float(base-a),
                                                     原路径距该最优秒=float(replay(tuple(actual_path), cap, near)[0] - a))
    assert abs(largest['只看下一组' if direct else '任意已知未来']['秒'] - actual['ss']) < 1e-9
    ram = prod.plan(65536, credit=131072, limit=16)
    assert ram['host'] > 15
    cap_guard = {'N': 65536, 'credit': 131072, 'limit': 16, '原plan返回host_GiB': ram['host'],
                 '名义两整组预算GiB': prod.slab(65536, 'u', 0, 8192, 32768, 'mid', False, 512, 8, False)['ppRAM']}
    old = []
    for name in ('variable', 'stress'):
        with (ROOT / f'theory/{name}.csv').open(encoding='utf8', newline='') as f:
            old.extend(csv.DictReader(f))
    report = {'边成本来源': schedule_path, '边成本SHA256': hashlib.sha256(sr).hexdigest(),
              '读取时CSV': {'行数': len(old), '节省超过1微秒': sum(float(r['saved']) > 1e-6 for r in old),
                           '最大节省秒': max(float(r['saved']) for r in old)},
              '12K穷举': small, '6K尾段': short, '尾段直接边界对照': profiles, '128K旧存档增益最大参数': largest,
              '内存上限两套口径': cap_guard}
    if hasattr(sched, 'quantum'):
        row = prod.slab(12288, 'u', 0, 4096, 4096, 'mid', False, 512, 8, False)
        atom = sched.quantum('mid')
        cap = credit_seconds(4096, 'mid')
        report['当前量子接口'] = {'量子秒': atom, '单表需求折量子': row['q'] / atom,
                                '按4096行信用换算量子': cap / atom, '第1期限空隙折量子': row['i1'] / atom}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', action='store_true')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    results = {'独立校验计数': run_small(), '反例': counterexamples()}
    if args.legacy:
        search_name = 'theory/search.py'
        chapter_name = '26-流式推理的约束与新算法.md'
        search_source = (ROOT / search_name).read_bytes()
        archived_search = (search_source.replace(b'C=2*ple_cost(credit,profile)',
                              b'sec=48*4224*.85/(GB*PROF[profile][4]);C=sec*credit')
                           .replace(b'        # Offline plan may have reserved slack on the preceding slab. Only its direct successor may claim it.\n', b'')
                           .replace(b'transit(t,max(y,t-2*z[\'q\']),C,', b'transit(t,y,C,')
                           .replace(b';prev=0;x=min(x,2*z[\'q\'])', b';prev=0'))
        assert hashlib.sha256(archived_search).hexdigest() == '50bdc62607d1c8d04bf4af568aafd7d762113c28622b12929c9313cca17f7981'
        results['只读项目数值对照'] = {'旧档参数': legacy_audit('agents/wave-06/critique/schedule_snapshot_v2.py', archived_search),
                                      '现行参数': legacy_audit('theory/schedule.py', search_source)}
        results['审查源SHA256'] = {search_name: hashlib.sha256(search_source).hexdigest(),
                                 chapter_name: hashlib.sha256((ROOT / chapter_name).read_bytes()).hexdigest()}
    text = json.dumps(results, ensure_ascii=False, indent=2) + '\n'
    if args.write:
        (HERE / 'results.json').write_text(text, encoding='utf8')
    else:
        sys.stdout.reconfigure(encoding='utf8')
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
