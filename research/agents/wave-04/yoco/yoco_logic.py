"""YOCO 行依赖与容量算术的可执行小模型；只用 Python 标准库。"""

import argparse
import unittest


def chunk_view(n, a, b, keep, w, valid, ratio, compact):
    assert 0 <= valid <= a < b <= n and keep >= w > 0
    cutoff = max(0, n - keep)
    start = min(b - 1, max(a, cutoff)) if compact else a
    ring = w + 1
    result = {}
    for p in range(start, b):
        keys = tuple(range(max(valid, p - w + 1, cutoff), p + 1))
        write = p >= b - ring and (not compact or p >= cutoff)
        result[p] = (keys, p % ring if write else -1, (p + 1) // ratio)
    return result


def enc_and_dec(seed, depth, w, replay_start=0, compact=False):
    """给定全长边界 hidden；整数局部和替代注意力，以隔离位置依赖。"""
    rows = range(replay_start if compact else 0, len(seed))
    layers = [{p: seed[p] for p in rows}]
    for _ in range(depth):
        prev = layers[-1]
        layers.append({p: prev[p] + sum(prev[k] for k in range(max(replay_start, p - w + 1), p + 1)) for p in rows})
    return layers


def closure(depth, w, seeds):
    needed = [set() for _ in range(depth + 1)]
    for layer, p in seeds:
        needed[layer].add(p)
    for layer in range(depth, 0, -1):
        for p in needed[layer]:
            needed[layer - 1].update(range(max(0, p - w + 1), p + 1))
    return needed


def evaluate_closed(seed, needed, w):
    out = [{p: seed[p] for p in needed[0]}]
    for rows in needed[1:]:
        prev = out[-1]
        out.append({p: 2 * prev[p] + sum(prev[k] for k in range(max(0, p - w + 1), p)) for p in rows})
    return out


def boundary_sources(tokens, ratio):
    """用组求和和乘二代替下投影及索引投影，保留压缩分组依赖。"""
    comp = [sum(tokens[i : i + ratio]) for i in range(0, len(tokens) - ratio + 1, ratio)]
    return comp, [2 * row for row in comp]


def prefix_plan(old, new, have_swa, keep=134, block=128):
    """有单一匹配旧前缀、SWA 锚点命中为布尔的 Q&A 策略简化。"""
    common = next((i for i, (x, y) in enumerate(zip(old, new)) if x != y), min(len(old), len(new)))
    hit = min(common, max(0, len(new) - keep)) // block * block
    return hit, hit if have_swa else max(0, hit - block)


def budget(n, keep, chunk=512):
    cutoff = max(0, n - keep)
    return n - cutoff + cutoff // chunk


class ReplayTests(unittest.TestCase):
    def test_mask_compact_all_chunk_shapes(self):
        for n in range(1, 14):
            for a in range(n):
                for b in range(a + 1, n + 1):
                    for valid in (0, a):
                        full = chunk_view(n, a, b, 5, 4, valid, 2, False)
                        small = chunk_view(n, a, b, 5, 4, valid, 2, True)
                        real = set(range(max(a, n - 5), b))
                        self.assertEqual(set(small), real or {b - 1})
                        for p, (keys, slot, compressed) in small.items():
                            expected = tuple(k for k in range(p + 1) if k >= valid and k >= n - 5 and p - k < 4)
                            self.assertEqual(full[p][0], keys)
                            self.assertEqual(keys, expected)
                            self.assertEqual(compressed, (p + 1) // 2)
                            if p not in real:
                                self.assertEqual((keys, slot), ((), -1))
        self.assertEqual(chunk_view(16, 11, 16, 5, 4, 0, 1, True)[15], ((12, 13, 14, 15), 0, 16))

    def test_mask_compact_same_but_off_differs(self):
        seed = [int(i == 7) for i in range(12)]
        off = enc_and_dec(seed, 3, 4)
        mask = enc_and_dec(seed, 3, 4, replay_start=8)
        compact = enc_and_dec(seed, 3, 4, replay_start=8, compact=True)
        self.assertEqual(len(compact), 4)
        for mask_layer, small_layer in zip(mask, compact):
            self.assertEqual(set(small_layer), set(range(8, 12)))
            self.assertEqual({p: mask_layer[p] for p in range(8, 12)}, small_layer)
        self.assertGreater(off[-1][11], compact[-1][11])
        self.assertGreater(off[-2][8], compact[-2][8])

    def test_exact_dependency_closure_matches_full_and_next_token(self):
        for n in (3, 20, 31):
            for d in (1, 3, 5):
                for w in (1, 4):
                    keep = w + 2
                    seeds = {(d, n - 1)} | {(l, p) for l in range(d) for p in range(max(0, n - keep), n)}
                    needed = closure(d, w, seeds)
                    length = max(keep + (d - 1) * (w - 1), 1 + d * (w - 1))
                    self.assertEqual(needed[0], set(range(max(0, n - length), n)))
                    x = [(p * 7) % 11 for p in range(n)]
                    full = enc_and_dec(x, d, w)
                    small = evaluate_closed(x, needed, w)
                    for l, p in seeds:
                        self.assertEqual(full[l][p], small[l][p])
                    # 回退 2 个位置再提交新 token；逐层从只剩窗口的状态读取。
                    q = max(0, n - 2)
                    next_x = 9
                    rebuilt_x = next_x
                    for l in range(d):
                        history = range(max(0, q - w + 1), q)
                        next_x = 2 * next_x + sum(full[l][p] for p in history)
                        rebuilt_x = 2 * rebuilt_x + sum(small[l][p] for p in history)
                    self.assertEqual(next_x, rebuilt_x)

    def test_drop_one_more_token_changes_exact_output(self):
        # 窗口 4、3 层：最晚输出可以经 3 条宽度为 3 的边读到 11-9=2。
        x = [int(p == 2) for p in range(12)]
        self.assertEqual(min(closure(3, 4, {(3, 11)})[0]), 2)
        self.assertGreater(enc_and_dec(x, 3, 4)[-1][11], enc_and_dec(x, 3, 4, 3, True)[-1][11])

    def test_start_of_chunk_is_not_a_new_prompt_and_old_index_key_matters(self):
        # C2 未完成组跨 chunk；比 1 主 KV 和索引都不能拿尾段替换。
        x = [41, 2, 3, 4, 5, 6]
        rows2, keys2 = boundary_sources(x, 2)
        self.assertEqual(rows2, [43, 7, 11])
        self.assertEqual(keys2, [86, 14, 22])
        self.assertNotEqual(rows2, boundary_sources(x[:1], 2)[0] + boundary_sources(x[1:], 2)[0])
        rows1, keys1 = boundary_sources(x, 1)
        self.assertEqual(rows1, x)
        self.assertEqual(max(range(len(keys1)), key=keys1.__getitem__), 0)
        self.assertNotEqual(max(range(3, len(keys1)), key=keys1.__getitem__), 0)
        self.assertNotEqual(chunk_view(16, 11, 16, 5, 4, 0, 2, True)[11][2], 1 // 2)

    def test_multiturn_prefix_swa_hit_and_miss(self):
        old = tuple(range(12))
        appended = old + (13, 14, 15, 16, 17, 18, 19, 20)
        edited = old[:7] + (-1,) + appended[8:]
        self.assertEqual(prefix_plan(old, appended, True, keep=5, block=4), (12, 12))
        self.assertEqual(prefix_plan(old, appended, False, keep=5, block=4), (12, 8))
        self.assertEqual(prefix_plan(old, edited, False, keep=5, block=4), (4, 0))
        self.assertEqual(prefix_plan(old, old, True, keep=5, block=4), (4, 4))
        self.assertEqual(prefix_plan(old, old[:2], False, keep=5, block=4), (0, 0))

    def test_local_budgets(self):
        self.assertEqual(budget(65536, 140), 267)
        self.assertEqual(budget(131072, 140), 395)
        self.assertEqual(budget(65536, 2547), 2670)
        self.assertEqual(budget(131072, 2547), 2798)
        self.assertEqual(budget(4, 140), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', action='store_true', help='输出 64/128 Ki token 的形状预算')
    args = parser.parse_args()
    if not args.budget:
        unittest.main(argv=['yoco_logic.py'], verbosity=2)
        return
    for n in (65536, 131072):
        for keep in (140, 2547):
            rows = budget(n, keep)
            fraction = (n - rows) / (2 * n)
            print(f'N={n} K={keep} U=512 consumer={rows} body_rows_saved={fraction:.4%} uniform_factor={1 / (1 - fraction):.4f}')


if __name__ == '__main__':
    main()
