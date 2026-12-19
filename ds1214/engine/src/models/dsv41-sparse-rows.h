#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace dsv41_sparse {

// 保留每个查询的索引顺序、重复位置与无效空位，FA 仍按原来的稀疏分段进行归约。
// 主机上的两段可一起取行。若原始窗口已在 GPU，只取压缩行，原始索引保持不变。
inline void gather(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * ids  = dst->src[0];
    const auto * comp = dst->src[1];
    const auto * raw  = dst->src[2];
    // 这里只读同图中原始窗口的固定形状，不通过元数据指针访问其存储。
    const int64_t boundary = static_cast<const ggml_tensor *>(userdata)->ne[2];
    const int64_t total = ggml_nelements(ids);
    const auto * index = static_cast<const int32_t *>(ids->data);
    const size_t bytes = comp->ne[0] * sizeof(ggml_fp16_t);
    for (int64_t i = total * ith / nth; i < total * (ith + 1) / nth; ++i) {
        const int64_t key = index[i];
        const bool valid = key >= 0 && key < boundary + comp->ne[2];
        const bool window = key < boundary;
        if (dst->type == GGML_TYPE_I32) {
            static_cast<int32_t *>(dst->data)[i] = !valid ? -1 :
                    int32_t(raw ? i : window ? key : boundary + i);
            continue;
        }
        auto * out = static_cast<char *>(dst->data) + i * dst->nb[2];
        const auto * src = window ? raw : comp;
        if (!valid || !src) {
            std::memset(out, 0, bytes);
            continue;
        }
        const int64_t row = window ? key : key - boundary;
        std::memcpy(out, static_cast<const char *>(src->data) + row * src->nb[2], bytes);
    }
}

struct selection {
    ggml_tensor * rows = nullptr;
    ggml_tensor * ids  = nullptr;
};

inline selection select(ggml_context * ctx, ggml_tensor * raw, ggml_tensor * comp,
                        ggml_tensor * ids, bool include_raw, int64_t min_history = 0) {
    // 看图中本层的压缩 KV 行数，避免按启动时的上下文容量决定短请求的计算路径。
    if (comp->ne[2] < min_history) { return {}; }
    if (!ids || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
            ids->ne[0] <= 2 || ids->ne[1] < 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            raw->type != GGML_TYPE_F16 || comp->type != raw->type || raw->ne[0] != comp->ne[0] ||
            raw->ne[1] != 1 || comp->ne[1] != 1 || raw->ne[3] != 1 || comp->ne[3] != 1 ||
            raw->nb[0] != sizeof(ggml_fp16_t) || comp->nb[0] != sizeof(ggml_fp16_t)) {
        return {};
    }
    const auto count = ggml_nelements(ids);
    const int64_t max_id = std::numeric_limits<int32_t>::max();
    if (count >= comp->ne[2] + (include_raw ? raw->ne[2] : 0) ||
            raw->ne[2] > max_id - comp->ne[2]) {
        return {};
    }
    ggml_tensor * args[] = {ids, comp, raw};
    const int n = include_raw ? 3 : 2;
    auto * rows = ggml_custom_4d(ctx, GGML_TYPE_F16, raw->ne[0], 1, count, 1,
            args, n, gather, GGML_N_TASKS_MAX, raw);
    auto * remap = ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0], ids->ne[1], 1, 1,
            args, n, gather, 1, raw);
    return {rows, remap};
}

} // namespace dsv41_sparse
