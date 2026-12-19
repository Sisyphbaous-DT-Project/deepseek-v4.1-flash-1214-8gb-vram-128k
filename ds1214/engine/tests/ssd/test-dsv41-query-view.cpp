#include "ggml-cpu.h"
#include "models/dsv41-query-view.h"
#include "models/dsv41-sparse-rows.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

using namespace dsv41_tail;

static void require(bool valid, const char * why) {
    if (!valid) { throw std::runtime_error(why); }
}

// 单查询和多行验证，原始窗口/压缩行跨界、重复项和无效索引都保留原有的归约位置。
static void test_selected_rows(int queries, bool include_raw) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({24*1024*1024, nullptr, false}), ggml_free);
    require(bool(ctx), "sparse fixture context");
    constexpr int dim = 512, window = 256, history = 3072, picks = 640;
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, dim, queries, 4, 1);
    auto * raw = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, dim, 1, window, 1);
    auto * comp = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, dim, 1, history, 1);
    auto * idx = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, picks, queries);
    for (auto * t : {q, raw, comp}) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ggml_set_f32_1d(t, int(i), float((i * 71 + t->ne[2]) % 911 - 455) / 1024.0f);
        }
    }
    for (int i = 0; i < queries*picks; ++i) {
        const int edge[] = {-1, window-1, window, window+history-1, window+history, 0, 0, window};
        const int id = (i % picks < 8) ? edge[i % picks] : (i * 197) % (window + history);
        ggml_set_i32_1d(idx, i, id);
    }
    require(!dsv41_sparse::select(ctx.get(), raw, comp, q, true).rows, "dense masks must be left alone");
    require(!dsv41_sparse::select(ctx.get(), raw, comp, idx, include_raw, history+1).rows,
            "short history should retain the original attention path");
    const auto picked = dsv41_sparse::select(ctx.get(), raw, comp, idx, include_raw, history);
    require(picked.rows && picked.ids, "sparse selection rejected");
    auto run_fa = [&](ggml_tensor * keys, ggml_tensor * ids) {
        auto * kv = ggml_permute(ctx.get(), keys, 0, 2, 1, 3);
        auto * out = ggml_flash_attn_ext(ctx.get(), q, kv, kv, ids, 1.0f/std::sqrt(float(dim)), 0, 0);
        ggml_flash_attn_ext_set_n_kv_max(out, picks);
        return out;
    };
    auto * all = ggml_concat(ctx.get(), raw, comp, 2);
    auto * smaller = include_raw ? picked.rows : ggml_concat(ctx.get(), raw, picked.rows, 2);
    auto * ref = run_fa(all, idx);
    auto * test = run_fa(smaller, picked.ids);
    auto * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, test);
    require(ggml_graph_compute_with_ctx(ctx.get(), gf, 4) == GGML_STATUS_SUCCESS, "sparse fixture graph");
    for (int i = 0; i < queries*picks; ++i) {
        const int key = ggml_get_i32_1d(idx, i);
        const int now = ggml_get_i32_1d(picked.ids, i);
        if (key < 0 || key >= window + history) {
            require(now == -1, "invalid slot unmasked");
        } else {
            require(now >= 0 && now < smaller->ne[2], "mapped slot out of bounds");
            require(std::memcmp(static_cast<char *>(all->data) + key * all->nb[2],
                                static_cast<char *>(smaller->data) + now * smaller->nb[2],
                                dim * sizeof(ggml_fp16_t)) == 0, "F16 row changed");
        }
    }
    require(std::memcmp(ref->data, test->data, ggml_nbytes(ref)) == 0, "sparse attention changed");
}

int main() {
    try {
        for (int n : {1, 3}) {
            test_selected_rows(n, true);
            test_selected_rows(n, false);
        }
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1024*1024, nullptr, false}), ggml_free);
        require(bool(ctx), "context allocation failed");
        auto * padded = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, 8);
        auto * topk = ggml_view_2d(ctx.get(), padded, 5, 7, padded->nb[1], padded->nb[1]);
        const std::array<int32_t, 5> values{-1, 17, 127, 128, 867};
        for (int r = 0; r < 7; ++r) {
            std::array<int32_t, 5> row = values;
            row[4] += r;
            std::memcpy(static_cast<char *>(topk->data) + r*topk->nb[1], row.data(), sizeof(row));
        }
        auto * part = query_columns(ctx.get(), topk, {13824, 13831}, {13827, 13830});
        require(part && part->ne[0] == 5 && part->ne[1] == 3 && part->nb[1] == topk->nb[1], "wrong I32 view shape");
        require(part->view_src == padded && part->view_offs == 4*padded->nb[1], "wrong nested view offset");
        require(query_columns(ctx.get(), topk, {13824, 13831}, {13824, 13831}) == topk, "full view replaced tensor identity");
        for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            auto * mask = ggml_new_tensor_2d(ctx.get(), type, 4, 7);
            for (int i = 0; i < 28; ++i) { ggml_set_f32_1d(mask, i, i % 4 == 0 ? -INFINITY : 0.0f); }
            auto * masked = query_columns(ctx.get(), mask, {13824, 13831}, {13828, 13831});
            require(masked && masked->ne[0] == 4 && masked->ne[1] == 3 && masked->type == type &&
                    masked->view_offs == 4*mask->nb[1], "wrong dense mask view");
            require(std::memcmp(masked->data, static_cast<char *>(mask->data) + 4*mask->nb[1],
                                3*mask->nb[1]) == 0, "dense mask bytes changed");
        }
        auto * batched = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I32, 5, 7, 2);
        auto * bad_type = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I16, 5, 7);
        require(!query_columns(ctx.get(), topk, {13824, 13832}, {13828, 13830}) &&
                !query_columns(ctx.get(), topk, {13824, 13831}, {13823, 13830}) &&
                !query_columns(ctx.get(), topk, {13824, 13831}, {13830, 13832}) &&
                !query_columns(ctx.get(), topk, {13824, 13831}, {13829, 13829}) &&
                !query_columns(ctx.get(), topk, {13831, 13824}, {13827, 13829}) &&
                !query_columns(ctx.get(), batched, {13824, 13831}, {13827, 13829}) &&
                !query_columns(ctx.get(), bad_type, {13824, 13831}, {13827, 13829}), "invalid query view accepted");
        auto * materialized = ggml_cont(ctx.get(), part);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, materialized);
        require(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS, "I32 view graph failed");
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 5; ++k) {
                require(ggml_get_i32_1d(materialized, j*5 + k) == values[k] + (k == 4 ? j+3 : 0), "key coordinates changed");
            }
        }
        std::puts("DSV4.1 query views: strided I32, dense F16/F32 and invalid domains passed");
        return 0;
    } catch (const std::exception & failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
