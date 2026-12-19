"""读取源码及头摘要，独立复算并复现仿真边界；仅向标准输出写入。"""
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil, floor, gcd, isclose, prod
from pathlib import Path
import json
import re
import sys

GB, GiB, MiB = 10**9, 2**30, 2**20
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data'
SRC = ROOT / 'simulations' / 'review_snapshot.py'  # pre-review version for reproducible counterexamples
PROFILE = SRC.with_name('profile.json')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def close(a, b):
    assert isclose(a, b, rel_tol=1e-11, abs_tol=1e-9), (a, b)


def padded(n, block=256):
    return ((n + block - 1) // block) * block


def anatomy(parts, layout):
    meta = parts[0]['metadata']
    ts = [t for part in parts for t in part['tensors']]
    by_name = {t['name']: t for t in ts}
    assert len(by_name) == len(ts) == 1043
    es = defaultdict(dict)
    sizes = defaultdict(int)
    for part in parts:
        for t in part['tensors']:
            expert = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight', t['name'])
            layer = re.match(r'blk\.(\d+)\.', t['name'])
            if expert:
                i, matrix = expert.groups()
                *dims, count = t['shape']
                elems = prod(dims)
                assert count == meta['deepseek41.expert_count'] and elems % 256 == 0
                size = elems // 256 * {19: 50, 16: 66}[t['q']]
                assert size * count == t['span']
                es[int(i)][matrix] = (size, t['absolute'], part['metadata']['split.no'])
            elif layer:
                sizes[int(layer[1])] += t['span']
    assert len(es) == len(sizes) == meta['deepseek41.block_count']
    assert all(set(group) == {'gate', 'up', 'down'} for group in es.values())
    sizes = [sizes[i] for i in sorted(sizes)]
    weights = [sum(v[0] for v in es[i].values()) for i in sorted(es)]
    disk = sum(x['size'] for x in parts)
    all_ex = sum(weights) * meta['deepseek41.expert_count']
    assert disk == layout['disk'] and all_ex == layout['bytes']['experts']
    assert sum(t['span'] for t in ts) + layout['overhead'] == disk
    assert sum(prod(t['shape']) for t in ts) == 748_494_643_824
    assert sum(sizes) + sum(t['span'] for t in ts if not t['name'].startswith('blk.')) + all_ex + layout['overhead'] == disk
    ple = by_name['per_layer_token_embd.weight']
    route_bytes = sum(weights) * meta['deepseek41.expert_used_count']
    out = by_name['output.weight']['span'] + by_name['output_norm.weight']['span']
    emb = by_name['token_embd.weight']['span']
    print(f'头部算术: {disk=} {all_ex=} {route_bytes=} dense_B={sum(sizes)+out} emb_B={emb} PLE_B={ple["span"]}')
    keys = [int(t['name'].split('.')[1]) for t in ts if t['name'].endswith('.indexer.attn_k.weight')]
    assert sorted(keys) == meta['deepseek41.attention.kv_source_layers']
    return meta, es, weights, sizes, by_name


def direct_bytes(es, n_experts, k):
    by_file = defaultdict(list)
    for i, group in es.items():
        ids = [(67 * i + 29 * j) % n_experts for j in range(k)]
        for span, absolute, shard in group.values():
            for j in ids:
                a = absolute + span * j
                by_file[shard].append((a // 4096 * 4096, padded(a + span, 4096)))
    total = 0
    for ranges in by_file.values():
        last = 0
        for a, b in sorted(ranges):
            total += max(0, b - max(a, last))
            last = max(last, b)
    return total


def kv_plan(meta, C, u, ngl, type_='f16'):
    counts = {'f16': (1, 2), 'q8_0': (32, 34), 'q4_0': (32, 18)}
    block, block_bytes = counts[type_]
    d, idx = (meta['deepseek41.attention.' + k] for k in ('key_length', 'indexer.key_length'))
    row_k, row_i = d // block * block_bytes, idx // block * block_bytes
    L = meta['deepseek41.block_count']
    raw = padded(min(C, meta['deepseek41.attention.sliding_window'] + u)) * row_k
    hist = padded(C) * (row_k + row_i)
    owners = meta['deepseek41.attention.kv_source_layers']
    ratios = meta['deepseek41.attention.compress_ratios']
    # CSA r=2、HCA r=1；LID 状态的环宽沿用 r=2。
    state = {i: 2 * 4 * (d * ratios[i] + idx * 2) for i in owners}
    first_gpu = max(0, L + 1 - ngl)
    whole = L * raw + len(owners) * hist + sum(state.values())
    dev = max(0, L - first_gpu) * raw + sum(hist + state[i] for i in owners if i >= first_gpu)
    exact_rows = sum(C // ratios[i] for i in owners)
    return whole, dev, exact_rows * (row_k + row_i)


def stationary_marginals(E, K, z):
    w = [rank ** -z for rank in range(1, E + 1)]
    lo, hi = 0., 1. / min(w)
    for _ in range(80):
        mid = (lo + hi) / 2
        if sum(min(1, mid * q) for q in w) < K:
            lo = mid
        else:
            hi = mid
    p = [min(1, (lo + hi) / 2 * q) for q in w]
    close(sum(p), K)
    return p


def occupancy(p, b, retain, f, hot):
    none = [(1 - q) * (1 - (1 - retain) * q) ** (b - 1) for q in p]
    active = [1 - q for q in none]
    count = sum(active)
    slots = f * len(p)
    selected = [max(0, min(1, slots - j)) for j in range(len(p))]
    hits = sum(q * s for q, s in zip(active, selected)) * hot + (1 - hot) * f * count
    assignment = sum(q * s for q, s in zip(p, selected)) * hot + (1 - hot) * f * sum(p)
    return count, hits / count, assignment / sum(p)


def model_module():
    if not sys.dont_write_bytecode:
        raise SystemExit('请使用 python -B，避免在源码目录生成字节码。')
    spec = spec_from_file_location('audited_sim', SRC)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    watched = [SRC, PROFILE, DATA / 'u-layout.json'] + [DATA / f'u{i}.json' for i in range(1, 6)]
    before = {p: sha256(p.read_bytes()).hexdigest() for p in watched}
    p = read(PROFILE)
    layout = read(watched[2]); parts = [read(x) for x in watched[3:]]
    meta, es, weights, sizes, tensors = anatomy(parts, layout)
    E, K, L = (p[k] for k in ('experts', 'topk', 'layers'))
    assert (E, K, L) == (384, 6, 40)
    route = sum(weights) * K
    routed_ops = 3 * p['hidden'] * p['intermediate'] * K * L
    aligned_read = direct_bytes(es, E, K)
    assert 0 <= aligned_read - route <= L * K * 3 * 8190
    print(f'冷路由: {routed_ops=} aligned_B={aligned_read} amp={aligned_read/route:.8f}')
    small_service = min(p['ssd_4k'], 4096 * p['qd'] / (p['latency_ms'] * 1e-3) / GB)
    avg_mat = sum(weights) / L / 3 / GB
    expert_service = min(p['ssd_random'], p['ssd_seq'], p['qd'] / (p['latency_ms'] * 1e-3 / avg_mat + 1 / p['ssd_seq']))
    ple = tensors['per_layer_token_embd.weight']; row = ple['span'] // ple['shape'][1]
    raw_ple_B = 48 * (4096 + row - gcd(row, 4096))
    print(f'单资源条件界: SSD={route/GB/expert_service:.6f}s 盘速={expert_service:.3f}GB/s 4KiB={small_service:.3f}GB/s RAM专家读={route/GB/p["ram_GBs"]*1e3:.3f}ms H2D全搬={route/GB/p["h2d"]*1e3:.3f}ms')
    print(f'PLE: 行={row}B 裸载荷={row*48}B 无复用页期望={raw_ple_B}B 时间={raw_ple_B/GB/small_service*1e3:.4f}ms')
    ple_hot = raw_ple_B * (1 - p['ple_reuse']) * p['ple_amp']
    for speed in (2, 3, 5, 10):
        # 单盘按大小类共享服务，采用配置速率并保守地将专家速率乘持续系数。
        h_min = 1 - (1 / speed - ple_hot / GB / small_service) * expert_service * p['sustained'] / (route * p['amp'] / GB)
        print(f'同盘条件必要命中 {speed}tok/s -> {max(0,h_min)*100:.2f}%')

    mod = model_module()
    current = mod.Model()
    close(current.disk, layout['disk'])
    print(f'缓存容量: 默认 {current.mem} grid={current.max_context()}')
    for C, ngl in ((8192, 21), (65536, 21), (1 << 20, 21), (8192, 40), (8192, 41)):
        for q in ('f16', 'q8_0', 'q4_0'):
            exp, device, rows_only = kv_plan(meta, C, min(512, C), ngl, q)
            m = mod.Model(context=C, ngl=ngl, kv=q)
            close(m.mem['kv_MiB'] * MiB, exp)
            delta = m.mem['gpu_kv_MiB'] * MiB - device
            assert delta == (3072 if ngl == 21 else 0)
            print(f'KV {C=} {ngl=} {q}: cap={exp/MiB:.6f}MiB GPU={device/MiB:.6f}MiB 真实已写行的历史载荷模型={rows_only/MiB:.3f}MiB GPU状态差={delta:.0f}B fit={m.mem["fit"]}')

    base = dict(zipf=0., retain=0., hot_fraction=0., overlap=0., pp_overlap=0., ple_reuse=0., cpu_batch_gain=1.)
    optimistic = dict(zipf=1.2, retain=.55, prefetch_recall=.75, prefetch_precision=.85)
    print('缓存与 prefill (条件): case cfrac h1 U512 h512 assignment-h512 SSD_GB/1 pp_GB pp_ms/tok pp_IO_floor_s cold/hot_decode_tps pp_tps')
    for label, override in (('低假设', base), ('默认', {}), ('偏乐观', optimistic)):
        m = mod.Model(**override)
        c = m.c
        frac = m.mem['ram_cache_GiB'] * GiB * c.cache_eff / layout['bytes']['experts']
        p_route = stationary_marginals(E, K, c.zipf)
        _, h1, _ = occupancy(p_route, 1, c.retain, frac, c.hot_fraction)
        u512, h512, assignment_h = occupancy(p_route, 512, c.retain, frac, c.hot_fraction)
        close(m.hits(1, True)[2], h1); close(m.hits(512, True)[0], u512); close(m.hits(512, True)[2], h512)
        pages = raw_ple_B * (1 - c.ple_reuse) * c.ple_amp
        read_1 = route * (1 - h1) * c.amp + pages
        read_pp_ex = sum(weights) * u512 * c.amp * (1 + 7 * (1 - h512))
        read_pp = read_pp_ex + 4096 * pages
        pp_io = read_pp_ex / GB / expert_service + 4096 * pages / GB / small_service
        a = m.report(); pp = m.prefill()
        close(pp['pp_GB'], read_pp / GB)
        assert pp['pp_s'] >= pp_io
        print(f'{label} {frac:.6f} {h1:.6f} {u512:.6f} {h512:.6f} {assignment_h:.6f} {read_1/GB:.6f} {pp["pp_GB"]:.6f} {pp["pp_s"]/4096*1e3:.6f} {pp_io:.6f} {a["decode_cold"]:.6f}/{a["decode_hot"]:.6f} {pp["pp_tps"]:.6f}; pp_s={pp["pp_s"]:.6f} TTFT={a["ttft_cold_s"]:.6f}/{a["ttft_hot_s"]:.6f}')
    biased = mod.Model(ram_cache=0, gpu_cache=0, hit_override=1.)
    no_cache = mod.Model(ram_cache=0, gpu_cache=0)
    assert biased.cfrac == 0 and biased.step(4096)['ssd_B'] == biased.step(4096)['ple_B']
    assert no_cache.step(4096)['ssd_B'] > route
    mixed = mod.Model(ngl=0, gpu_share=1, gpu_free=1.5, gpu_misc=.75, gpu_margin=.75)
    assert mixed.mem['fit'] and mixed.mem['free_gpu_GiB'] == mixed.c.gpu_margin and mixed.step(4096)['pcie_B'] > route
    overflow = mod.Model(context=1024, prompt=4096, gpu_cache=5)
    assert not overflow.mem['fit'] and not overflow.report()['used_ctx_ok'] and overflow.report()['pp_tps'] > 0
    assert current.prefill(n=1, past=-1)['pp_tps'] > 0

    # 隔离条件：关闭多项假设，以确定重复收益和超批次共享是否真的依赖调度。
    dag = mod.Model(ngl=0, overlap=1., prefetch_recall=1., prefetch_precision=1., ssd_random=5., ssd_seq=5.)
    dt = dag.step(4096, trace=True)
    for entry in dt['layers'][1:]:
        d, io, cpu, path = (entry[k] for k in ('dense_s', 'io_s', 'cpu_expert_s', 'critical_s'))
        safe = d + entry['attn_s'] + cpu + dag.c.sync_ms / 1000
        if path < safe - 1e-9:
            print(f'DAG 同一 CPU 资源层下界反例: 层={entry["layer"]} I/O={io*1e3:.4f}ms 报告={path*1e3:.4f}ms CPU+同步={safe*1e3:.4f}ms')
            break
    else:
        raise AssertionError('没有复现逐层 CPU 服务时间被抵扣')

    super_base = dict(base, ram_cache=0)
    b0, b1 = mod.Model(**super_base), mod.Model(**super_base, superbatch=2048)
    pp0, pp1 = b0.prefill(), b1.prefill()
    assert pp0['pp_GB'] > pp1['pp_GB'] and pp0['pp_steps'] == 8 and pp1['pp_steps'] == 2
    print(f'无持久专家缓存 superbatch 反例: 512 -> {pp0["pp_GB"]:.6f}GB {pp0["pp_s"]:.6f}s; 2048 -> {pp1["pp_GB"]:.6f}GB {pp1["pp_s"]:.6f}s; 已声明激活={b1.mem["activation_MiB"]:.3f}MiB')

    head = mod.Model(gpu_dense=1, ubatch=1, batch=1)
    # n=15：第一步后剩七组×二；最后一组走仅计算字节的手工补头分支。
    n = 15
    got = head.prefill(n=n)['pp_s']
    per_layer = head.step(1, 1, False, True, head=False)['critical_s']
    per_layer += sum(2 * head.step(start + .5, 1, True, True, head=False)['critical_s'] for start in range(2, 16, 2))
    head_actual = head.step(15, 1, True, True, head=True)['critical_s'] - head.step(15, 1, True, True, head=False)['critical_s']
    head_manual = got - per_layer
    close(head_manual, head.out / GB / head.c.gpu_GBs)
    assert head_actual > head_manual
    print(f'分组末项补头: {head_manual*1e3:.6f}ms; 直接头增量 {head_actual*1e3:.6f}ms')

    only_io = mod.Model(ram_cache=0, gpu_cache=0, zipf=0., retain=0., ple_reuse=1., extra_ms=0., sync_ms=0., overlap=0., pp_overlap=0., concat=0., ssd_random=.02, spec_len=4, spec_union=.25)
    o = only_io.report(); a = sum(.75**i for i in range(5)); union_ratio = E * (1-(1-K/E)**5) / K
    assert union_ratio / a > 1 and o['spec_tps'] > o['decode_hot']
    print(f'投机纯 I/O 反例: A={a:.6f}, U5/U1={union_ratio:.6f}, B/output 倍数={union_ratio/a:.6f}, 模型 speedup={o["spec_tps"]/o["decode_hot"]:.6f}, 路由极限 speedup={a/union_ratio:.6f}')
    assert before == {p: sha256(p.read_bytes()).hexdigest() for p in watched}
    print('只读断言通过；源码、配置和主选头摘要 SHA-256 与运行前一致。')


if __name__ == '__main__':
    main()
