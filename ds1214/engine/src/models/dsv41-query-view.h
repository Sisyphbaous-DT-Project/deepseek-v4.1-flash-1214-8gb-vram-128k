#pragma once

#include "dsv41-tail-plan.h"
#include "ggml.h"

#include <limits>

namespace dsv41_tail {

inline ggml_tensor * query_columns(ggml_context * ctx, ggml_tensor * tensor, rows source, rows query) {
    if (!ctx || !tensor || source.begin >= source.end || query.begin >= query.end ||
            query.begin < source.begin || query.end > source.end ||
            tensor->ne[0] <= 0 || tensor->ne[1] != int64_t(source.end - source.begin) ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return nullptr;
    }
    if (tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_I32) {
        return nullptr;
    }
    if (tensor->nb[0] != ggml_type_size(tensor->type) || tensor->nb[1] == 0) {
        return nullptr;
    }
    if (query.begin == source.begin && query.end == source.end) {
        return tensor;
    }
    const auto offset = query.begin - source.begin;
    if (offset > (std::numeric_limits<size_t>::max() - tensor->view_offs)/tensor->nb[1]) {
        return nullptr;
    }
    return ggml_view_2d(ctx, tensor, tensor->ne[0], query.end - query.begin, tensor->nb[1], offset*tensor->nb[1]);
}

} // namespace dsv41_tail
