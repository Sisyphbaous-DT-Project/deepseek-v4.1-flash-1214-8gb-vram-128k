#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>

namespace ssd { namespace place {

// 权重的驻留跨度与专家列的计算边界相互独立。P02 从头部裁行，末批的右边界不变。
inline int expert_group_limit() {
    static const int rows = [] {
        const auto * env = std::getenv("INFERSSD_EXPERT_UBATCH");
        if (!env) { return 0; }
        char * end = nullptr;
        const long n = std::strtol(env, &end, 10);
        return end != env && !*end && n > 0 && n <= INT_MAX ? int(n) : 0;
    }();
    return rows;
}

// row 以当前层的有效行从零起算，返回该行所在批的开区间终点。
inline int expert_group_end(int total, int row, int limit) {
    if (limit <= 0 || limit >= total) { return total; }
    return row + 1 + (total - 1 - row) % limit;
}

// routes 按压紧后的行号递增。只有含 GPU 路由的原行被送往设备。
inline int expert_route_count(const int32_t * routes, int count, const int32_t * original,
                              int total, int limit) {
    if (count < 2 || limit <= 0 || limit >= total) { return count; }
    auto row = [original](int i) { return original ? original[i] : i; };
    const int end = expert_group_end(total, row(routes[0]), limit);
    if (row(routes[count - 1]) < end) { return count; }
    return int(std::lower_bound(routes + 1, routes + count, end,
            [row](int i, int boundary) { return row(i) < boundary; }) - routes);
}

}} // namespace ssd::place
