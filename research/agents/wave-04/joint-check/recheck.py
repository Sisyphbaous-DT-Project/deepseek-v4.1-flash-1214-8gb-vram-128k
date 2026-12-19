"""第二轮只读反证：独立尺寸/流量/DAG 算式，再调用被审计原型作对照。"""
from hashlib import sha256
from math import ceil, isclose
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
PROTO = ROOT / 'prototypes'
YOCO = ROOT / 'agents' / 'wave-04' / 'yoco'
SIM = ROOT / 'simulations'
MiB, GiB, GB = 2**20, 2**30, 10**9
W, D, B, U = 128, 20, 8192, 512
WIDTH, E, TOP = 5120, 384, 6


def close(a, b):
    assert isclose(a, b, abs_tol=1e-8, rel_tol=1e-10), (a, b)


def align(n, k=256):
    return ceil(n / k) * k


def boundary_width(rollback):
    return max(1 + D * (W - 1), (W + rollback) + (D - 1) * (W - 1))


def impulse(n, keep):
    edge = n - boundary_width(0)
    begin = max(0, n - keep)
    xs = [int(i == edge) for i in range(begin, n)]
    for _ in range(D):
        prefix = [0]
        for x in xs:
            prefix.append(prefix[-1] + x)
        xs = [prefix[i + 1] - prefix[max(0, i + 1 - W)] for i in range(len(xs))]
    return xs[-1]


def marginals(z):
    w = [i ** -z for i in range(1, E + 1)]
    lo, hi = 0, 1 / min(w)
    for _ in range(80):
        x = (lo + hi) * .5
        if sum(min(1, x * y) for y in w) < TOP:
            lo = x
        else:
            hi = x
    return [min(1, (hi + lo) * .5 * y) for y in w]


def active(probs, n, retain=.08):
    return E - sum((1 - q) * (1 - (1 - retain) * q) ** (n - 1) for q in probs)


def kv_bytes(C, u):
    return 40 * align(min(C, W + u)) * 1024 + 4 * align(C) * 1280 + 36864


def graph_bytes(C, u):
    tile = min(u, max(64, (64 * MiB // (4 * C)) // 64 * 64))
    terms = (1024 * C, 4 * C * (tile + u), u * (64 * WIDTH + 8 * 64 * 512))
    return sum(terms), 4 * C * tile


def main():
    if not sys.dont_write_bytecode:
        raise SystemExit('请使用 python -B，禁止生成项目字节码缓存。')
    layout_path = ROOT / 'data' / 'u-layout.json'
    inputs = [PROTO / (x + '.py') for x in ('joint', 'long', 'stripe')]
    inputs += [SIM / 'model.py', SIM / 'profile.json', layout_path, *sorted(YOCO.glob('*'))]
    hashes = {p: sha256(p.read_bytes()).digest() for p in inputs if p.is_file()}
    sys.path.insert(0, str(PROTO))
    import joint
    import long
    import stripe

    print('一、滑窗闭包与环槽（合成）')
    assert [boundary_width(q) for q in (0, 6, 19, 20)] == [2541, 2547, 2560, 2561]
    tail = {k: impulse(2700, k) for k in (140, 2540, 2541, 2560, 2700)}
    assert tail == {140: 0, 2540: 0, 2541: 1, 2560: 1, 2700: 1}
    capped = align(W + U)
    ring = [None] * capped
    for i in range(B):
        ring[i % capped] = i
    assert ring[0] != 0
    staged = align(B + W - 1)
    print(f'宽度={[(r,boundary_width(r)) for r in (0,6,19,20)]}，最左脉冲对末行={tail}；预写全组时槽0={ring[0]}，整组 staging={staged} vs {capped} 槽')

    print('二、独立路由流量、预算，对照原型（条件预测）')
    lay = json.loads(layout_path.read_text(encoding='utf-8'))
    sizes = [r['expert'] for r in lay['layers']]
    f, back = sum(sizes[:20]), sum(sizes[20:])
    assert (f + back) * E == lay['bytes']['experts']
    probs = marginals(.60)
    v = {n: active(probs, n) for n in (140, 512, 2560, B)}
    for b, count in v.items():
        close(count, joint.uniq(b))
    print(f'组内唯一专家数/层={v}；64K/128K 全长 IO 不从专家容量减去已扫过的其他层')
    activ = B * (11 * WIDTH * 4 + 72 + 96 + 192 + 512 * 4 + 2048 * 4)
    long_activ = B * (11 * WIDTH * 4 + 72 + 96 + 192)
    hc = 4 * WIDTH * 4 * B
    assert (activ - long_activ) / MiB == 80 and hc / MiB == 640
    prefill_rows = {}
    test_rows = {}
    for N in (65536, 131072):
        graph, fused_score = graph_bytes(N, U)
        max_dense = max(long.m.out, *(d for _, d, _, _ in long.m.rows))
        root = graph + kv_bytes(N, U) + 16 * max(sizes) + max_dense + .70 * GiB
        close(long.m.budget(N)['kv_MiB'], kv_bytes(N, U) / MiB)
        close(long.m.budget(N)['workspace_each_MiB'], graph / MiB)
        for mode, k in (('all', N), ('exact', 2560), ('short', 140)):
            r = joint.calc(N, B, B, mode, 'uu', 144, .65, True)
            count = v[B] * (N // B)
            read = (count * f + (count if mode == 'all' else v[k]) * back) * 1.002
            close(r['expert_GB'], read / GB)
            close(r['pp_GPU'], (root + activ) / GiB)
            assert r['fit'] and r['pp_s'] >= max(r['io_s'], r['gpu_s'], r['pcie_s'])
            s = joint.calc(N, B, B, mode, 'uu', 144, .65, True, 'stretch')
            p0 = N * .15 * 202752 / GB / .117
            ts0 = N / (s['pp_s'] + p0)
            assert ts0 < 140
            actual_chunks = k + (N - k) // U
            print(f'{N=} {mode}: read={r["expert_GB"]:.3f}GB; test={r["pp_s"]:.3f}s/{r["pp_tps"]:.3f}tok/s GPU条件上界={N/r["gpu_s"]:.3f}; stretch={s["pp_tps"]:.3f} 无PLE复用={ts0:.3f}；保留占位时查询行={actual_chunks}')
            prefill_rows[N, mode] = s
            test_rows[N, mode] = r
        l = long.estimate(N, B, *long.profiles['test'], 'gpu')
        spill = long.estimate(N, B, *long.profiles['test'], 'host')
        close(l['vram'], (root + long_activ) / GiB)
        close(l['vram'] - spill['vram'], hc / GiB)
        close(spill['pcie_s'] - l['pcie_s'], (hc * 40 * (N // B)) / GB * (1/12.4 + 1/11.5))
        r = test_rows[N, 'exact']
        unfused = 8 * N * 32 * 64
        vm_unfused = r['pp_GPU'] + (unfused - fused_score) / GiB
        vm_hc = r['pp_GPU'] + hc / GiB
        assert vm_unfused > 4.95
        assert (vm_hc > 4.95) == (N == 131072)
        print(f'{N=} KV={kv_bytes(N,U)/MiB:.3f}MiB 图={graph/MiB:.1f}MiB；joint={r["pp_GPU"]:.6f}GiB，未融合={vm_unfused:.6f}GiB，加一份HC={vm_hc:.6f}GiB；long GPU/host={l["vram"]:.6f}/{spill["vram"]:.6f}GiB，spill加时={spill["seconds"]-l["seconds"]:.6f}s')
        P = N - 2560
        proj = (WIDTH*512 + 512*128) * P
        print(f'{N=} L20 省略行={P}，其K/LID写={P*1280/MiB:.3f}MiB，两矩阵={proj/GB:.6f}GMAC；粗放全HC往返={P*4*WIDTH*4/GB*(1/12.4+1/11.5):.6f}s')
    assert prefill_rows[131072, 'exact']['pp_tps'] > 140 and prefill_rows[65536, 'exact']['pp_tps'] < 140
    assert prefill_rows[65536, 'short']['pp_tps'] > 140
    close(joint.calc(131072, B, B, 'exact', 'uu', 144, .65, True, kv='q4_0')['pp_GPU'], test_rows[131072,'exact']['pp_GPU'])

    print('三、现模型接口与调度反例（合成）')
    r = joint.Model(context=65536, prompt=65536, output=1024).report()
    assert not r['used_ctx_ok'] and 'pp_tps' not in r and test_rows[65536, 'exact']['fit']
    noop = joint.Model(ngl=1).step(4096, U, pp=True, head=False)
    assert noop['gpu_s'] == 0 and noop['h2d_B'] == U * 4 * WIDTH * 4
    assert not joint.Model(topk=4, expert_bpw=1.125, ple_row=84).report()['shape_proxy']
    print(f'无 GPU 算子的 ngl=1 中间批仍报 H2D={noop["h2d_B"]/MiB:.1f}MiB；N=C、输出1024：joint fit=True，新 model 拦截。')
    routes = [[5, 0, 1, 2, 3, 4]] * B
    out, peak, fetched = stripe.finish(routes, [1.] * B, [[1.] * TOP] * B, [0.] * B, lambda e, x: x, [1] * TOP, 'id')
    assert out == [6.] * B and fetched == TOP and peak == 5 * B
    ref = stripe.run(1214, 259, 16, 16, 'reference')
    for policy in ('id', 'weighted', 'reverse'):
        assert stripe.run(1214, 259, 63, 16, policy)['digest'] == ref['digest']
    print(f'稀有/迟到首 rank 反例：待归约峰值 {peak} 条 / {peak*WIDTH*4/MiB:.1f}MiB；另复跑 stripe 因果摘要三策略。')
    assert hashes == {p: sha256(p.read_bytes()).digest() for p in hashes}
    print(f'{len(hashes)} 份只读输入哈希一致；所有断言通过。')


if __name__ == '__main__':
    main()
