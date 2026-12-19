#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace dsv41_tail {

struct rows {
    uint32_t begin;
    uint32_t end;
};

// 从请求末尾反推，先纳入本层全部查询，再补足左侧历史、向前对齐下一批。
// 最前面的不等长分片仍以相同的右边界对齐。运算先扩宽，以覆盖极大的窗口。
inline uint32_t aligned_tail(uint32_t query, uint32_t history, uint32_t micro, uint32_t length) {
    const uint64_t width = uint64_t(query) + history;
    return uint32_t(std::min<uint64_t>(length, micro ? (width + micro - 1) / micro * micro : width));
}

struct layer_rows {
    rows complete;
    rows raw;
};

struct cold_tail_plan {
    rows owner_history;
    std::vector<layer_rows> layers;
};

inline std::optional<cold_tail_plan> plan_cold_tail(uint32_t positions, uint32_t layers, uint32_t sw_window,
        uint32_t committed_raw_rows, uint32_t output_rows) {
    if (!positions || !layers || !sw_window || !output_rows || output_rows > positions) {
        return std::nullopt;
    }
    cold_tail_plan plan{{0, positions}, std::vector<layer_rows>(layers)};
    const uint32_t left = sw_window - 1;
    const uint32_t commit_begin = positions - std::min(positions, committed_raw_rows);
    uint32_t complete_begin = positions - output_rows;
    for (auto it = plan.layers.rbegin(); it != plan.layers.rend(); ++it) {
        const uint32_t visible_begin = complete_begin - std::min(complete_begin, left);
        const uint32_t raw_begin = std::min(visible_begin, commit_begin);
        *it = {{complete_begin, positions}, {raw_begin, positions}};
        complete_begin = raw_begin;
    }
    return plan;
}

// P02 从请求尾端计算有效行，专家计算切分也从尾端向前对齐。
// 单行走独立的解码语义，不能作为无输出的首个微批。
inline int microbatch_count(uint32_t total, uint32_t width, bool partial) {
    if (width < 2 || total <= width || total > uint64_t(width) * 8) { return 0; }
    const uint32_t first = total % width;
    if (first == 1 || (first && !partial)) { return 0; }
    return 1 + int((total - 1) / width);
}

inline rows microbatch(uint32_t total, uint32_t width, int count, int index) {
    const uint32_t end = total - uint32_t(count - 1 - index) * width;
    return { index ? end - width : 0, end };
}

// Keep the shared pair and its causal dependencies together when the admitted
// window permits. Shorten only the pass preceding the tail; never enlarge a
// checkpoint or override the memory fitter. A small leading fragment may share
// some raw history with the final pass but must not become a one-row decode.
inline uint32_t prefill_group(uint32_t remaining, uint32_t admitted, uint32_t front,
                              uint32_t layers, uint32_t window) {
    if (!layers || !window || front < window || admitted < window || remaining <= admitted) {
        return std::min(remaining, admitted);
    }
    const uint64_t raw = 2 + uint64_t(layers) * (window - 1);
    const uint32_t tail = uint32_t(std::min<uint64_t>(admitted, ((raw + window - 1) / window) * window));
    return std::min({front, admitted, std::max(window, remaining - tail)});
}

} // namespace dsv41_tail
