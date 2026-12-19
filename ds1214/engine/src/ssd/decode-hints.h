#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace dsv41_hints {

// 多行 Top-6 的倒数排名融合。60 可整除 1 到 6，整数计分可以精确处理同分。
// 只在读队列使用此顺序。分值相同时保留原先按名次、再按行号的先后关系。
inline int rank_sum(const int32_t * ids, int rows, int32_t (&out)[64]) {
    if (rows < 2 || rows > 42) { return 0; }
    std::array<int, 384> score{};
    std::array<int, 384> first{};
    std::array<int32_t, 42 * 6> unique;
    int n = 0;
    for (int k = 0; k < 6; ++k) {
        for (int r = 0; r < rows; ++r) {
            const int32_t e = ids[6 * r + k];
            if (e < 0 || e >= int(score.size())) { return 0; }
            if (score[e] == 0) {
                first[e] = n;
                unique[n++] = e;
            }
            score[e] += 60 / (k + 1);
        }
    }
    const int count = std::min(n, 64);
    std::partial_sort(unique.begin(), unique.begin()+count, unique.begin()+n, [&](int a, int b) {
        return score[a] != score[b] ? score[a] > score[b] : first[a] < first[b];
    });
    std::copy_n(unique.begin(), count, out);
    return count;
}

} // namespace dsv41_hints
