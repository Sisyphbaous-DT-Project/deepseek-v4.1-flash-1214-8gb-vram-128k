#pragma once

#include <array>
#include <algorithm>
#include <cmath>
#include <bitset>
#include <cstdint>

namespace dsv41_groups {

// 每次只使用已计算出的本层 Top-6。一个微批即使超过候选上限也必须完整提交。
struct wait_history {
    std::array<double,384> us{};
    double mean = 0;
    void observe(const int32_t * ids, int rows, double wait_us) {
        if (!ids || rows < 1 || !(wait_us >= 0) || !std::isfinite(wait_us)) { return; }
        std::bitset<384> used;
        for (int i = 0; i < rows * 6; ++i) {
            if (ids[i] < 0 || ids[i] >= 384) { return; }
            used.set(size_t(ids[i]));
        }
        const double sample = wait_us / used.count();
        mean = mean > 0 ? (7 * mean + sample) / 8 : sample;
        for (size_t i = 0; i < us.size(); ++i) {
            if (used[i]) { us[i] = us[i] > 0 ? (3*us[i]+sample)/4 : sample; }
        }
    }
    double cost(const std::bitset<384> & active) const {
        double total = 0;
        for (size_t i = 0; i < us.size(); ++i) {
            if (active[i]) { total += us[i] > 0 ? (mean + us[i])/2 : mean; }
        }
        return total;
    }
};

struct partition {
    std::array<int, 8> end = {};
    std::array<int, 8> distinct = {};
    int count = 0;
    int cost = 0;
    double predicted_us = 0;
};

inline partition plan(const int32_t * ids, int rows, int micro, int limit, const wait_history * prior = nullptr) {
    partition single;
    single.end[0] = rows;
    single.count = 1;
    if (!ids || rows < 1 || micro <= 0 || limit <= 0 || limit > 384 || rows > 8LL * micro) { return single; }
    const int n = 1 + (rows - 1) / micro;
    std::array<std::bitset<384>, 8> seen{};
    for (int row = 0; row < rows; ++row) {
        // P02 可裁短第一段，末端仍和原微批对齐。
        auto & mask = seen[n - 1 - (rows - 1 - row) / micro];
        for (int k = 0; k < 6; ++k) {
            const int id = ids[std::size_t(row) * 6 + k];
            if (id < 0 || id >= 384) { return single; }
            mask[std::size_t(id)] = true;
        }
    }
    // 同层专家的布局等宽，最小化每组权重并集的总大小。相同代价优先较少的组。
    std::array<int, 9> cost{}, groups{}, next{}, distinct{};
    std::array<double,9> elapsed{};
    const bool weighted = prior && prior->mean > 0;
    for (int i = n - 1; i >= 0; --i) {
        std::bitset<384> active;
        for (int j = i; j < n; ++j) {
            active |= seen[j];
            const int items = int(active.count());
            if (j != i && items > limit) { break; }
            const int candidate = items + cost[j + 1];
            const double estimate = weighted ? prior->cost(active) + elapsed[j+1] : double(candidate);
            if (j == i || estimate < elapsed[i] ||
                    (estimate == elapsed[i] && (candidate < cost[i] ||
                    (candidate == cost[i] && groups[j+1]+1 <= groups[i])))) {
                elapsed[i] = estimate;
                next[i] = j + 1;
                distinct[i] = items;
                cost[i] = candidate;
                groups[i] = groups[j + 1] + 1;
            }
        }
    }
    partition out;
    out.cost = cost[0];
    out.predicted_us = weighted ? elapsed[0] : 0;
    for (int i = 0; i < n; i = next[i]) {
        out.distinct[out.count] = distinct[i];
        out.end[out.count++] = rows - (n - next[i]) * micro;
    }
    return out;
}

} // namespace dsv41_groups
