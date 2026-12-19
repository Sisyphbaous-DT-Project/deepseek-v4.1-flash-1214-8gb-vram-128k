// Modified for DS1214 v28 by Sisyphbaous-DT-Project. See the repository NOTICE.
#include "models.h"
#include "deepseek41-candidate.h"
#include "deepseek41-engram.h"
#include "dsv41-query-view.h"
#include "dsv41-sparse-rows.h"

#include "llama-engram.h"
#include "llama-impl.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-mmap.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


// DeepSeek-V4.1.
//
// Ported from vcruz305/llama.cpp runtime/deepseek41 @ 5210c7c: src/models/deepseek41.cpp plus the
// DeepSeek-V4 helpers it inherits from upstream src/models/deepseek4.cpp.
//
// Shares almost everything with DeepSeek-V4: the hyper-connection stream, the MoE, the latent
// attention and the compressed KV cache. Three things differ.
//
// 1. The hyper-connection coefficients lag by one sublayer. A sublayer computes the mix that the
//    NEXT one consumes, so attention uses what the previous layer's FFN produced.
// 2. There is no learned hyper-connection head; the last layer's FFN mix collapses the copies.
// 3. The engram tables: n-gram keyed lookups added into the stream at a few layers.
//
// The sparse attention also differs. V4.1 compresses KV on a few source layers and the layers after
// each source read the same rows, and it derives index keys from that shared latent rather than
// from a second compressor. See build_attention_v41().
//
// 压缩长度超过 candidate_topk_blocks * candidate_block_size 后，源层生成候选块，
// 后续同压缩率的索引层在允许块内选择历史位置。短上下文直接使用全部块。
//
// Differences from the upstream port:
//  - no per-model classes in this tree, so the engram constants live on llama_model;
//  - hyper-connection mixing always uses plain ggml ops (the fused DSV4 HC kernels are not ported);
//  - wo_a is loaded 2D and reshaped in the graph;
//  - no per-layer input embedding extraction and no MTP graph.

namespace {

float dsv41_rope_attn_factor(float freq_scale, float ext_factor) {
    if (ext_factor == 0.0f) {
        return 1.0f;
    }

    return 1.0f / (1.0f + 0.1f*logf(1.0f/freq_scale));
}

size_t dsv41_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

ggml_tensor * dsv41_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, dsv41_elem_offset(t, i0));
}

ggml_tensor * dsv41_view_2d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], dsv41_elem_offset(t, i0));
}

ggml_tensor * dsv41_hc_affine(ggml_context * ctx, ggml_tensor * x, ggml_tensor * scale, ggml_tensor * base) {
    x = ggml_mul(ctx, x, scale);
    x = ggml_add(ctx, x, base);
    return x;
}

// mean over the hyper-connection copies: [n_embd, hc, n_tokens] -> [n_embd, n_tokens]
ggml_tensor * dsv41_hc_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t hc = x->ne[1];

    ggml_tensor * acc = ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx, acc, 1.0f/hc);
}

struct dsv41_state_tensors {
    ggml_tensor * kv    = nullptr;
    ggml_tensor * score = nullptr;
};

dsv41_state_tensors dsv41_build_state_restore(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        int32_t il) {
    dsv41_state_tensors restored = {
        state->get_kv_all(ctx, il),
        state->get_score_all(ctx, il),
    };

    if (inp.state_restore_src_idxs == nullptr || inp.state_restore_dst_idxs == nullptr) {
        return restored;
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, restored.kv, inp.state_restore_src_idxs);
    restored.kv = state->cpy_kv(ctx, kv_rows, inp.state_restore_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, restored.score, inp.state_restore_src_idxs);
    restored.score = state->cpy_score(ctx, score_rows, inp.state_restore_dst_idxs, il);

    return restored;
}

dsv41_state_tensors dsv41_build_state_snapshot(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        ggml_tensor * source_kv,
        ggml_tensor * source_score,
        int32_t il) {
    if (inp.state_snapshot_src_idxs == nullptr || inp.state_snapshot_dst_idxs == nullptr ||
            source_kv == nullptr || source_score == nullptr) {
        return {};
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, source_kv, inp.state_snapshot_src_idxs);
    ggml_tensor * kv = state->cpy_kv(ctx, kv_rows, inp.state_snapshot_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, source_score, inp.state_snapshot_src_idxs);
    ggml_tensor * score = state->cpy_score(ctx, score_rows, inp.state_snapshot_dst_idxs, il);

    return { kv, score };
}

// The reference narrows the index sources after layer 20 to the candidate blocks of layer 20 (vLLM
// deepseek_v41 config: candidate_source_layer_id 20, candidate_topk_blocks 2048, candidate_block_size 8).
// The GGUF does not carry these keys. LLAMA_DSV41_CANDIDATE=0 turns the filter off.
static constexpr int32_t DSV41_CANDIDATE_SOURCE      = 20;
static constexpr int64_t DSV41_CANDIDATE_TOPK_BLOCKS = 2048;
static constexpr int64_t DSV41_CANDIDATE_BLOCK_SIZE  = 8;

void dsv41_engram_prefetch_rows(const ggml_tensor * table, const std::vector<int32_t> & rows, int layer) {
    if (!table || !table->data || !table->buffer || !ggml_backend_buffer_is_host(table->buffer)) {
        return;
    }
    // advisory only: on failure the row is read by the regular fault in get_rows
    (void) llama_prefetch_rows(table->data, table->nb[1], table->ne[1], rows.data(), rows.size(), layer);
}

void dsv41_engram_decode_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * rows  = dst->src[1];
    GGML_ASSERT(table != nullptr && rows != nullptr);
    if (ith == 0) { llama_engram_consume(table->data); }
    GGML_ASSERT(table->type == GGML_TYPE_I8 && table->ne[0] == (int64_t) LLAMA_DSV41_ENGRAM_ROW_BYTES);
    GGML_ASSERT(rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[0] == (int64_t) LLAMA_DSV41_ENGRAM_DIM);
    GGML_ASSERT(table->nb[0] == 1 && dst->nb[0] == sizeof(float));

    const int32_t * row_ids = static_cast<const int32_t *>(rows->data);
    const int64_t n_rows = ggml_nelements(rows);
    GGML_ASSERT(dst->ne[1] * dst->ne[2] * dst->ne[3] == n_rows);

    for (int64_t i = ith; i < n_rows; i += nth) {
        const int32_t row = row_ids[i];
        if (row < 0 || row >= table->ne[1]) {
            GGML_ABORT("DeepSeek-V4.1 Engram row %" PRId32 " is outside [0, %" PRId64 ")", row, table->ne[1]);
        }
        const uint8_t * raw = static_cast<const uint8_t *>(table->data) + (size_t) row*table->nb[1];
        float * out = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + (size_t) i*dst->nb[1]);
        const auto status = llama_dsv41_engram_decode_row(raw, out);
        if (status != llama_dsv41_engram_decode_status::ok) {
            GGML_ABORT("invalid e4m3_e8m0_32_row264 Engram value in row %" PRId32 " (status %u)",
                       row, (unsigned) status);
        }
    }
}

// Engram n-gram hash: each token gathers n_cols rows of this layer's table (llama_dsv41_engram_hash). The hash runs
// host-side because ggml has no 64 bit integers and no xor. Look-back stops at the start of the sequence and at the
// tokens the compressed token map marks -1, and the map folds case and accents together first.
class llm_graph_input_engram : public llm_graph_input_i {
public:
    llm_graph_input_engram(const llama_model & model,
                           const llama_kv_cache_dsv4_raw_context * mctx,
                           int eg, bool advise) : model(model), mctx(mctx), eg(eg), advise(advise) {}
    virtual ~llm_graph_input_engram() = default;

    void set_input(const llama_ubatch * ubatch) override;
    // the ubatch's rows, read ahead before the graph takes its memory
    void prefetch(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx)->get_raw();
        idx_ubatch = nullptr; // a reused input works its rows out again
        const int64_t n_cols = (model.hparams.engram_max_ngram_size - 1) * model.hparams.engram_n_head;
        return rows->ne[0] == n_cols * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [n_cols * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_dsv4_raw_context * mctx;

    // which engram layer this is, so the right multipliers and buckets are used
    const int eg;
    // whether the rows are read ahead (model.engram_prefetch)
    const bool advise;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;

    // the rows of the ubatch prefetch() worked out, which its set_input() takes
    std::vector<int32_t> idx;
    const llama_ubatch * idx_ubatch = nullptr;

    void compute_rows(const llama_ubatch * ubatch);
};

void llm_graph_input_engram::prefetch(const llama_ubatch * ubatch) {
    compute_rows(ubatch);
    idx_ubatch = ubatch;
    if (advise) {
        const auto layer = model.hparams.engram_layer_ids[eg];
        dsv41_engram_prefetch_rows(model.layers[layer].engram_embd, idx, layer);
    }
}

void llm_graph_input_engram::set_input(const llama_ubatch * ubatch) {
    if (idx_ubatch != ubatch) {
        compute_rows(ubatch);
        if (advise) {
            const auto layer = model.hparams.engram_layer_ids[eg];
            dsv41_engram_prefetch_rows(model.layers[layer].engram_embd, idx, layer);
        }
    }
    idx_ubatch = nullptr;
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

void llm_graph_input_engram::compute_rows(const llama_ubatch * ubatch) {
    const auto & hp = model.hparams;

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.engram_max_ngram_size;
    const int64_t n_heads  = hp.engram_n_head;
    const int64_t n_cols   = (n_gram - 1) * n_heads;
    const int64_t n_prev   = n_gram - 1;

    const llama_dsv41_engram_hash_params params = {
        n_gram, n_heads,
        model.engram_multipliers.data() + (size_t) eg*n_gram,
        model.engram_primes.data()      + (size_t) eg*n_cols,
        model.engram_offsets.data()     + (size_t) eg*n_cols,
        model.engram_token_map.data(), model.engram_token_map.size(),
        model.engram_pad_id,
    };

    idx.assign(size_t(n_cols * n_tokens), 0);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "engram n-gram lookups do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    llama_dsv41_engram_hash(params, n_tokens, ubatch->token, ubatch->pos, prev.data(), idx.data());
}

} // namespace

llm_build_deepseek41::rope_cfg llm_build_deepseek41::layer_rope_cfg(int il) const {
    // A layer that reads a compressed stream rotates with the compressor's base and YaRN; a plain
    // sliding window layer rotates with the model's base and no scaling.
    if (hparams.dsv4_compress_ratios[il] == 0) {
        return { freq_base, 1.0f, 0.0f, dsv41_rope_attn_factor(1.0f, 0.0f), 0.0f, 0.0f, 0 };
    }

    return {
        hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
        dsv41_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow, n_ctx_orig,
    };
}

ggml_tensor * llm_build_deepseek41::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * weights,
        int           il) const {
    GGML_UNUSED(il);
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hparams.dsv4_hc_mult);

    if (cparams.ssd_hc_fused) {
        return ggml_dsv4_hc_pre(ctx0, x, weights);
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih*x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, weights, 1, nt, weights->nb[1], ih*weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }

    return result;
}

ggml_tensor * llm_build_deepseek41::build_hc_sinkhorn(
        ggml_tensor * comb,
        int           il) const {
    GGML_UNUSED(il);

    // comb is [dst_hc, src_hc, n_tokens]. Sinkhorn follows the reference:
    // row softmax over dst, one column normalization, then repeated row/column normalization.
    comb = ggml_soft_max(ctx0, comb);

    ggml_tensor * eps = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    eps = ggml_fill(ctx0, eps, hparams.dsv4_hc_eps);

    comb = ggml_add(ctx0, comb, eps);

    auto norm_cols = [&]() {
        ggml_tensor * comb_src_dst = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));
        ggml_tensor * col_sum = ggml_sum_rows(ctx0, comb_src_dst);
        col_sum = ggml_add(ctx0, col_sum, eps);
        col_sum = ggml_permute(ctx0, col_sum, 1, 0, 2, 3);
        comb = ggml_div(ctx0, comb, col_sum);
    };

    auto norm_rows = [&]() {
        ggml_tensor * row_sum = ggml_sum_rows(ctx0, comb);
        row_sum = ggml_add(ctx0, row_sum, eps);
        comb = ggml_div(ctx0, comb, row_sum);
    };

    norm_cols();
    for (uint32_t i = 1; i < hparams.dsv4_hc_sinkhorn_iters; ++i) {
        norm_rows();
        norm_cols();
    }

    return comb;
}

// derive the pre / post / comb coefficients from the stream, without collapsing it
void llm_build_deepseek41::build_hc_mixes(
        ggml_tensor *  x,
        ggml_tensor *  hc_fn,
        ggml_tensor *  hc_scale,
        ggml_tensor *  hc_base,
        ggml_tensor ** pre,
        ggml_tensor ** post,
        ggml_tensor ** comb,
        int il) const {
    const int64_t hc         = hparams.dsv4_hc_mult;
    const int64_t hc_dim     = hc*n_embd;
    const int64_t hc_mix_dim = (2 + hc)*hc;
    const int64_t nt         = x->ne[2];

    GGML_ASSERT(hc == 4);
    GGML_ASSERT(hc_fn->ne[1] == hc_mix_dim);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, norm_rms_eps);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = dsv41_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = dsv41_view_1d(ctx0, hc_scale, 1, 1);

    ggml_tensor * base_pre  = dsv41_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post = dsv41_view_1d(ctx0, hc_base, hc, hc);

    *pre = dsv41_view_2d(ctx0, mixes, hc, nt, 0);
    *pre = dsv41_hc_affine(ctx0, *pre, scale_pre, base_pre);
    *pre = ggml_sigmoid(ctx0, *pre);
    *pre = ggml_scale_bias(ctx0, *pre, 1.0f, hparams.dsv4_hc_eps);
    cb(*pre, "hc_pre", il);

    *post = dsv41_view_2d(ctx0, mixes, hc, nt, hc);
    *post = dsv41_hc_affine(ctx0, *post, scale_post, base_post);
    *post = ggml_sigmoid(ctx0, *post);
    *post = ggml_scale(ctx0, *post, 2.0f);
    cb(*post, "hc_post", il);

    if (cparams.ssd_hc_fused) {
        *comb = ggml_dsv4_hc_comb(ctx0, mixes, hc_scale, hc_base, hparams.dsv4_hc_eps,
                (int32_t) hparams.dsv4_hc_sinkhorn_iters);
    } else {
        ggml_tensor * scale_comb = dsv41_view_1d(ctx0, hc_scale, 1, 2);
        ggml_tensor * base_comb  = dsv41_view_1d(ctx0, hc_base, hc*hc, 2*hc);

        *comb = dsv41_view_2d(ctx0, mixes, hc*hc, nt, 2*hc);
        *comb = dsv41_hc_affine(ctx0, *comb, scale_comb, base_comb);
        *comb = ggml_reshape_3d(ctx0, *comb, hc, hc, nt);
        *comb = build_hc_sinkhorn(*comb, il);
    }
    cb(*comb, "hc_comb", il);
}

ggml_tensor * llm_build_deepseek41::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        ggml_tensor * comb,
        int il) const {
    GGML_UNUSED(il);
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hparams.dsv4_hc_mult);

    if (cparams.ssd_hc_fused) {
        return ggml_dsv4_hc_post(ctx0, x, residual, post, comb);
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];

    ggml_tensor * out = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * post_dst = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], dst*post->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, x, post_dst);

        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * res_src = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], src*residual->nb[1]);
            ggml_tensor * comb_src_dst = ggml_view_2d(ctx0, comb, 1, nt, comb->nb[2],
                    dst*comb->nb[0] + src*comb->nb[1]);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, res_src, comb_src_dst));
        }

        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llm_build_deepseek41::build_inp_engram(int il) {
    const int64_t n_cols  = (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
    const int64_t key_len = hparams.engram_key_length;

    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_engram>(model, mctx_cur->get_raw(), model.engram_index(il), cparams.ssd_engram_prefetch);

    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols * n_tokens);
    ggml_set_input(inp->rows);
    ggml_tensor * rows = inp->rows;
    res->add_input(std::move(inp));

    // gather then flatten, laying the buckets out slowest, as the reference does
    ggml_tensor * emb = nullptr;
    if (hparams.engram_e4m3_e8m0_32_row264) {
        ggml_tensor * args[] = { model.layers[il].engram_embd, rows };
        emb = ggml_custom_4d(ctx0, GGML_TYPE_F32, key_len, n_cols, n_tokens, 1,
                             args, 2, dsv41_engram_decode_op, GGML_N_TASKS_MAX, nullptr);
        ggml_backend_sched_set_tensor_backend(sched, rows, backend_cpu);
        ggml_backend_sched_set_tensor_backend(sched, emb, backend_cpu);
    } else {
        emb = ggml_get_rows(ctx0, model.layers[il].engram_embd, rows);
    }
    emb = ggml_reshape_2d(ctx0, emb, key_len * n_cols, n_tokens);
    cb(emb, "engram_embd", il);

    return emb;
}

ggml_tensor * llm_build_deepseek41::build_engram(
        ggml_tensor * x,
        ggml_tensor * emb,
        int il) const {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc*n_embd;
    const int64_t nt     = x->ne[2];

    // one projection makes a key per hc copy plus one value they all share
    ggml_tensor * kv = build_lora_mm(model.layers[il].engram_wkv, emb);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, hc_dim, nt, kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, n_embd, nt, kv->nb[1], hc_dim*kv->nb[0]));

    // The gate scales reach ggml_mul, which takes only f32, and a file quantized before the
    // quantizer learned to skip them carries them quantized. get_rows dequantizes.
    auto as_f32 = [&](ggml_tensor * w) {
        if (w->type == GGML_TYPE_F32) {
            return w;
        }
        ggml_tensor * ids = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) w->ne[1], 1.0f), GGML_TYPE_I32);
        return ggml_get_rows(ctx0, w, ids);
    };

    // normalized per (token, hc copy) over n_embd, not jointly over the copies. The reference keeps
    // engram_q and engram_k apart but only ever uses their product, so applying one to each side of
    // the dot product gives the same result; a file that stores the product (engram_gate) applies it
    // to the query side alone.
    auto grouped_norm = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_reshape_3d(ctx0, t, n_embd, hc, nt);
        t = ggml_rms_norm(ctx0, t, norm_rms_eps);
        if (w) {
            t = ggml_reshape_2d(ctx0, t, hc_dim, nt);
            t = ggml_mul(ctx0, t, ggml_reshape_2d(ctx0, w, hc_dim, 1));
        }
        return ggml_reshape_3d(ctx0, t, n_embd, hc, nt);
    };

    const llama_layer & layer = model.layers[il];
    ggml_tensor * k = grouped_norm(key, layer.engram_gate ? nullptr : as_f32(layer.engram_k));
    ggml_tensor * q = grouped_norm(x,   as_f32(layer.engram_gate ? layer.engram_gate : layer.engram_q));

    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, q));
    s = ggml_scale(ctx0, s, 1.0f/sqrtf((float) n_embd));

    // the signed square root before the sigmoid, as the reference's copysign: a zero dot gates 0.50025
    ggml_tensor * gate = llama_dsv41_engram_gate(ctx0, s);
    cb(gate, "engram_gate", il);

    // the value is shared across the copies, only the gate differs
    ggml_tensor * v = ggml_reshape_3d(ctx0, value, n_embd, 1, nt);
    v = ggml_repeat_4d(ctx0, v, n_embd, hc, nt, 1);

    return ggml_add(ctx0, x, ggml_mul(ctx0, v, gate));
}

ggml_tensor * llm_build_deepseek41::build_compressed_kv_from_state(
        ggml_tensor * kv_state,
        ggml_tensor * score_state,
        ggml_tensor * state_read_idxs,
        ggml_tensor * comp_pos,
        ggml_tensor * norm,
        int64_t ratio,
        int64_t n_embd_head,
        const char * name,
        int il,
        ggml_tensor ** pre_rope) const {
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_blocks         = comp_pos ? comp_pos->ne[0] : 0;

    GGML_ASSERT(n_blocks > 0);
    GGML_ASSERT(state_read_idxs);
    GGML_ASSERT(state_read_idxs->ne[0] == ratio*n_blocks);
    GGML_ASSERT(n_embd_head >= n_embd_head_rope);

    ggml_tensor * kv = ggml_get_rows(ctx0, kv_state, state_read_idxs);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, ratio, n_blocks);
    cb(kv, name, il);

    ggml_tensor * score = ggml_get_rows(ctx0, score_state, state_read_idxs);
    score = ggml_reshape_3d(ctx0, score, n_embd_head, ratio, n_blocks);
    cb(score, name, il);

    ggml_tensor * values = ggml_cont(ctx0, ggml_permute(ctx0, kv, 1, 0, 2, 3));
    ggml_tensor * scores = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));

    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * comp = ggml_mul(ctx0, values, weights);
    comp = ggml_sum_rows(ctx0, comp);
    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
    cb(comp, name, il);

    comp = build_norm(comp, norm, nullptr, LLM_NORM_RMS, il);
    cb(comp, name, il);

    // V4.1 derives its index keys from the pooled latent before it is rotated, because the rotated
    // form is what goes into the cache.
    if (pre_rope) {
        *pre_rope = comp;
    }

    comp = ggml_rope_ext(ctx0, comp, comp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv41_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    comp = ggml_rope_set_offset(comp, n_embd_head_nope);
    cb(comp, name, il);

    return comp;
}

ggml_tensor * llm_build_deepseek41::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
        const char * name,
        int il) const {
    GGML_ASSERT(kq_mask);
    GGML_ASSERT(top_k);

    ggml_tensor * fused = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    if (ggml_backend_dev_supports_op(model.dev_layer(il), fused)) {
        cb(fused, name, il);
        return fused;
    }

    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3],
            kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // f32 rows whatever the mask type: set_rows writes them into kq_mask_all in place, so it has to run
    // where kq_mask_all lives, and Metal only takes f32 rows. Left to the CPU, the scheduler copied the
    // mask before the rows landed and every compressed position stayed masked. 0 is exact in f16.
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k,
            kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3],
            kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);
    cb(kq_mask_top_k, name, il);

    return kq_mask_top_k;
}

ggml_tensor * llm_build_deepseek41::build_raw_attention(
        llm_graph_input_dsv4_raw * inp_attn,
        ggml_tensor * q,
        ggml_tensor * kv,
        ggml_tensor * sinks,
        float kq_scale,
        int il) const {
    GGML_ASSERT(hparams.is_swa(il));

    ggml_tensor * k_rot = inp_attn->self_k_rot;

    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_cur = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    ggml_tensor * raw_idxs = inp_attn->get_kq_raw_idxs();
    ggml_tensor * kq_mask  = nullptr;
    int64_t       n_kv_max = 0;
    if (raw_idxs != nullptr && can_use_fa_sparse_idx(model.dev_layer(il),
            q->ne[0], q->ne[0], q->ne[2] / k->ne[3], k->ne[2],
            q->ne[1], k->ne[1], k->ne[3], raw_idxs->ne[0], k->type, k->type, sinks != nullptr)) {
        kq_mask  = raw_idxs;
        n_kv_max = raw_idxs->ne[0];
    } else {
        kq_mask = inp_attn->get_kq_mask();
    }

    ggml_tensor * out = build_attn_mha(q, k, k, nullptr, kq_mask, sinks, nullptr, n_kv_max, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_raw", il);

    return out;
}

// Undo the rotation the query carried into attention, then the grouped output projection. wo_a is
// block diagonal over groups, each projecting only its own heads, hence a batched mul_mat.
ggml_tensor * llm_build_deepseek41::build_attention_tail(
        ggml_tensor * out,
        ggml_tensor * inp_pos,
        int64_t nt,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim      = (n_head/n_groups)*n_embd_head;

    const rope_cfg rc = hparams.dspark_dsv41
        ? rope_cfg{freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0}
        : layer_rope_cfg(il);

    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    out = ggml_rope_set_offset(out, n_embd_head_nope);
    cb(out, "attn_derope", il);

    out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, nt);
    out = ggml_permute(ctx0, out, 0, 2, 1, 3);

    // the loader keeps wo_a as the file stores it, (o_group_dim, o_lora_rank * n_groups)
    ggml_tensor * wo_a = ggml_reshape_3d(ctx0, layer.wo_a, layer.wo_a->ne[0], o_lora_rank, n_groups);

    ggml_tensor * oa = ggml_mul_mat(ctx0, wo_a, out);
    cb(oa, "attn_wo_a", il);

    oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
    oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "attn_out", il);

    return out;
}

// Queries per indexer tile. The unfused path holds n_comp x n_idx_head f32 per query twice (the
// product and its permuted copy); the fused path holds the [n_comp, n_tile] f32 score matrix
// alongside its per-tile mask and top-k scratch. Size tiles for the largest compressed width in the
// current reserve horizon, so the reserve graph also covers shorter contexts in the same phase.
static int64_t dsv41_indexer_tile_tokens(int64_t n_comp, int64_t n_idx_head, int64_t n_tokens, bool fused) {
    // 保持同一进程预留图与执行图的切片上限一致。小于 64 行的余量仍沿用同一种乘法路径。
    static const int64_t score_cap_mib = []() -> int64_t {
        const char * value = std::getenv("INFERSSD_INDEXER_MIB");
        if (value && *value) {
            char * end = nullptr;
            const long mib = std::strtol(value, &end, 10);
            if (*end == '\0' && mib >= 8 && mib <= 256) {
                return mib;
            }
            LLAMA_LOG_WARN("INFERSSD_INDEXER_MIB expects 8..256, using the default indexer tile\n");
        }
        return 256;
    }();
    const int64_t budget = std::min<int64_t>(score_cap_mib, fused ? 64 : 256) << 20;
    const int64_t per_token = fused
            ? n_comp * int64_t(sizeof(float))
            : 2 * n_comp * n_idx_head * int64_t(sizeof(float));
    const int64_t fit = budget / std::max<int64_t>(per_token, 1);
    if (fit >= n_tokens) {
        return n_tokens;
    }
    // whole multiples of 64 keep every tile on the same matmul path as a full ubatch
    return std::min<int64_t>(n_tokens, std::max<int64_t>(64, fit / 64 * 64));
}

static int64_t dsv41_indexer_max_comp(int64_t n_comp, int64_t n_comp_capacity, int64_t ratio, int64_t n_ctx_reserve) {
    const int64_t max_comp = GGML_PAD((n_ctx_reserve + ratio - 1) / ratio, 256);
    return std::max<int64_t>(n_comp, std::min<int64_t>(n_comp_capacity, max_comp));
}

// Streaming binary-tree concatenation along dim 1: keeps O(N log M) total copy work instead of
// O(N * M) linear growth while expanding each merge immediately so dead intermediates are freed.
static void dsv41_concat_tree_push(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        std::vector<ggml_tensor *> & tree,
        ggml_tensor  * tile) {
    ggml_tensor * cur = tile;
    for (size_t lvl = 0; ; ++lvl) {
        if (lvl == tree.size()) {
            tree.push_back(cur);
            return;
        }
        if (tree[lvl] == nullptr) {
            tree[lvl] = cur;
            return;
        }
        cur = ggml_concat(ctx0, tree[lvl], cur, 1);
        ggml_build_forward_expand(gf, cur);
        tree[lvl] = nullptr;
    }
}

static ggml_tensor * dsv41_concat_tree_finish(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        const std::vector<ggml_tensor *> & tree) {
    ggml_tensor * out = nullptr;
    for (ggml_tensor * node : tree) {
        if (node != nullptr) {
            out = out ? ggml_concat(ctx0, node, out, 1) : node;
            ggml_build_forward_expand(gf, out);
        }
    }
    return out;
}

// Score this layer's queries against the shared index keys and open the best compressed positions
// in the compressed-attention mask. The keys were published by an earlier layer, so this only
// builds the query side.
// 同图诊断不把参考输出送回模型。索引分数有合法的 -inf 遮罩，注意力结果只接受有限值。
template<bool masked>
static void dsv41_compare_f32(ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched,
        ggml_backend_t cpu, ggml_tensor * result, ggml_tensor * reference, int il) {
    GGML_ASSERT(result->type == GGML_TYPE_F32 && reference->type == result->type &&
            ggml_are_same_shape(reference, result) && ggml_is_contiguous(result) && ggml_is_contiguous(reference));
    auto compare = [](ggml_tensor * dst, int, int, void *) {
        const auto * actual = static_cast<const float *>(dst->src[0]->data);
        const auto * expected = static_cast<const float *>(dst->src[1]->data);
        const int64_t count = ggml_nelements(dst->src[0]);
        int64_t unequal = 0, nonfinite = 0, ignored = 0;
        float delta = 0;
        for (int64_t i = 0; i < count; ++i) {
            unequal += int(std::memcmp(actual+i, expected+i, sizeof(float)) != 0);
            if (masked && actual[i] == -INFINITY && expected[i] == -INFINITY) {
                ++ignored;
                continue;
            }
            nonfinite += int(!std::isfinite(actual[i]) || !std::isfinite(expected[i]));
            delta = std::max(delta, std::abs(actual[i] - expected[i]));
        }
        *static_cast<int32_t *>(dst->data) = int32_t(unequal == 0 && nonfinite == 0);
        LLAMA_LOG_INFO("[%s] name=%s count=%lld different=%lld nonfinite=%lld max_abs=%.9g masked=%lld\n",
                masked ? "ssd_index_compare" : "ssd_fa_compare", dst->name, (long long) count,
                (long long) unequal, (long long) nonfinite, double(delta), (long long) ignored);
    };
    ggml_tensor * pair[] = {result, reference};
    auto * check = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, pair, 2, compare, 1, nullptr);
    ggml_format_name(check, "%s-%d", masked ? "idx_compare" : "kv_compare", il);
    ggml_backend_sched_set_tensor_backend(sched, check, cpu);
    ggml_build_forward_expand(gf, check);
}

// 只在显式诊断时旁读查询的 Top-K。使用图中实际的位置张量，不让日志节点参与注意力。
static void dsv41_trace_selection(ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched,
        ggml_backend_t cpu, ggml_tensor * indices, ggml_tensor * positions, const llama_ubatch & batch,
        int il, uint32_t ratio, uint32_t offset, uint32_t picked, uint32_t begin) {
    static const int64_t from = []() -> int64_t {
        const auto * option = std::getenv("INFERSSD_TRACE_SELECTION_FROM");
        if (!option) { return -1; }
        char * end = nullptr;
        const auto value = std::strtoll(option, &end, 10);
        return end != option && !*end && value > 0 && value <= INT32_MAX ? value : -1;
    }();
    if (from < 0 || !sched || !cpu || !batch.pos || !batch.token || batch.n_pos != 1 || batch.n_seqs_unq != 1 ||
            begin >= batch.n_tokens || indices->type != GGML_TYPE_I32 || indices->ne[0] < picked ||
            indices->ne[1] > batch.n_tokens - begin || indices->ne[2] != 1 || indices->ne[3] != 1 ||
            positions->type != GGML_TYPE_I32 || positions->ne[0] < 1 || positions->ne[0] > batch.n_tokens) { return; }
    // 尾裁投影传入的坐标已是查询后缀，begin 和 end 仍相对完整微批。
    const uint32_t pos_begin = batch.n_tokens - uint32_t(positions->ne[0]);
    if (begin < pos_begin) { return; }
    const uint32_t end = begin + uint32_t(indices->ne[1]);
    if (end == begin || batch.pos[end-1] < from) { return; }
    // 诊断面向末尾问题和短生成。截断过大的单批请求，避免复制整段长历史。
    const uint32_t rows = uint32_t(std::min<int64_t>({64, indices->ne[1], batch.pos[end-1] - from + 1}));
    auto * ids = ggml_view_2d(ctx, indices, picked, rows, indices->nb[1], (end-begin-rows)*indices->nb[1]);
    auto * pos = ggml_view_1d(ctx, positions, rows, (end-pos_begin-rows)*positions->nb[0]);
    auto emit = [](ggml_tensor * dst, int, int, void *) {
        const auto * idx = static_cast<const int32_t *>(dst->src[0]->data);
        const auto * qp  = static_cast<const int32_t *>(dst->src[1]->data);
        const int64_t k = dst->src[0]->ne[0];
        for (int64_t i = 0; i < dst->src[0]->ne[1]; ++i) {
            std::string line;
            line.reserve(8*k);
            for (int64_t j = 0; j < k; ++j) {
                if (j) { line += ','; }
                line += std::to_string(idx[i*k + j]);
            }
            LLAMA_LOG_INFO("[ssd_selection] source=%s pos=%d ids=%s\n", dst->name, int(qp[i]), line.c_str());
        }
        *static_cast<int32_t *>(dst->data) = 1;
    };
    ggml_tensor * inputs[] = {ggml_cont(ctx, ids), pos};
    auto * probe = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, inputs, 2, emit, 1, nullptr);
    ggml_format_name(probe, "pick-%d-%u-%u", il, ratio, offset);
    ggml_backend_sched_set_tensor_backend(sched, probe, cpu);
    ggml_build_forward_expand(gf, probe);
}

ggml_tensor * llm_build_deepseek41::build_indexer_mask(
        llm_graph_input_dsv4 * inp_dsv4,
        compressed_query_view history,
        ggml_tensor * qr,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int64_t * n_top_k_out,
        bool use_sparse_idx,
        int il,
        ggml_tensor * raw_idxs_override) const {
    const auto & layer = model.layers[il];

    const int64_t n_idx_head      = hparams.indexer_n_head;
    const int64_t n_idx_head_dim  = hparams.indexer_head_size;
    const int64_t n_idx_head_rope = hparams.n_rot();
    const int64_t n_idx_head_nope = n_idx_head_dim - n_idx_head_rope;
    const int64_t nt              = cur->ne[1];

    GGML_ASSERT(history.mask);
    GGML_ASSERT(n_idx_head_dim >= n_idx_head_rope);

    ggml_tensor * idx_q = build_lora_mm(layer.indexer_attn_q_b, qr);
    idx_q = ggml_reshape_3d(ctx0, idx_q, n_idx_head_dim, n_idx_head, nt);
    idx_q = ggml_rope_ext(ctx0, idx_q, inp_pos, nullptr, n_idx_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv41_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    idx_q = ggml_rope_set_offset(idx_q, n_idx_head_nope);
    cb(idx_q, "idx_q", il);

    ggml_tensor * idx_k_rot = inp_dsv4->get_lid().k_rot;
    if (idx_k_rot) {
        idx_q = llama_mul_mat_hadamard(ctx0, idx_q, idx_k_rot);
        cb(idx_q, "idx_q_rot", il);
    }

    // one weight per head, scaled so the score matches the reference's softmax_scale * n_heads**-0.5
    ggml_tensor * idx_w = build_lora_mm(layer.indexer_proj, cur);
    idx_w = ggml_scale(ctx0, idx_w, 1.0f/sqrtf(float(n_idx_head_dim*n_idx_head)));
    cb(idx_w, "idx_weights", il);

    ggml_tensor * idx_k = inp_dsv4->mctx->get_lid()->get_k(ctx0, il);
    const int64_t n_comp_capacity = idx_k->ne[2]; // keep the capacity before slicing to the current width

    const int64_t n_comp = history.mask->ne[0];
    GGML_ASSERT(n_comp > 0);
    GGML_ASSERT(n_comp <= idx_k->ne[2]);

    idx_k = ggml_view_4d(ctx0, idx_k,
            idx_k->ne[0], idx_k->ne[1], n_comp, idx_k->ne[3],
            idx_k->nb[1], idx_k->nb[2], idx_k->nb[3], 0);
    cb(idx_k, "idx_k", il);

    const int64_t n_stream = idx_k->ne[3];

    const uint32_t n_top_k = n_comp < hparams.indexer_top_k ? n_comp : hparams.indexer_top_k;
    *n_top_k_out = n_top_k;

    // below topk_blocks*block_size rows every block is a candidate and the filter changes nothing
    const bool candidate = n_stream == 1 &&
        il >= DSV41_CANDIDATE_SOURCE && DSV41_CANDIDATE_SOURCE < int32_t(n_layer) &&
        hparams.dsv41_is_index_source(DSV41_CANDIDATE_SOURCE) &&
        hparams.dsv4_compress_ratios[il] == hparams.dsv4_compress_ratios[DSV41_CANDIDATE_SOURCE] &&
        n_comp > DSV41_CANDIDATE_TOPK_BLOCKS*DSV41_CANDIDATE_BLOCK_SIZE;
    if (candidate && il == DSV41_CANDIDATE_SOURCE) {
        // every query tile writes its rows of the block scores here; the candidates are picked once afterwards
        candidate_scores = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
                (n_comp + DSV41_CANDIDATE_BLOCK_SIZE - 1)/DSV41_CANDIDATE_BLOCK_SIZE, nt);
    }

    auto make_4d = [&](ggml_tensor * q_in, ggml_tensor * w_in) {
        ggml_tensor * q4 = ggml_view_4d(ctx0, q_in,
                q_in->ne[0], q_in->ne[1], q_in->ne[2]/n_stream, n_stream,
                q_in->nb[1], q_in->nb[2], q_in->nb[3]/n_stream, 0);
        ggml_tensor * w4 = ggml_view_4d(ctx0, w_in,
                w_in->ne[0], w_in->ne[1]/n_stream, w_in->ne[2], n_stream,
                w_in->nb[1], w_in->nb[2]/n_stream, w_in->nb[3]/n_stream, 0);
        return std::pair<ggml_tensor *, ggml_tensor *>{ q4, w4 };
    };

    const int64_t ratio       = hparams.dsv4_compress_ratios[il];
    const int64_t n_comp_tile = dsv41_indexer_max_comp(n_comp, n_comp_capacity, ratio, n_ctx_reserve);
    const int64_t n_tile_fused = n_stream == 1
            ? dsv41_indexer_tile_tokens(n_comp_tile, n_idx_head, nt, /*fused=*/true)
            : nt;

    // Probe fused lightning_indexer support on a scratch stack context with the tile shape so no
    // unused full-context mask/score tensors linger in ctx0 and Vulkan span limits match tiled ops.
    bool fused_indexer = false;
    {
        alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
        ggml_init_params p = { sizeof(buf), buf, true };
        ggml_context * pctx = ggml_init(p);
        const int64_t n_probe_tps = n_tile_fused / n_stream;
        ggml_tensor * pq      = ggml_new_tensor_4d(pctx, idx_q->type, idx_q->ne[0], idx_q->ne[1], n_probe_tps, n_stream);
        ggml_tensor * pk_full = ggml_new_tensor_4d(pctx, idx_k->type, idx_k->ne[0], idx_k->ne[1], n_comp_capacity, n_stream);
        ggml_tensor * pk      = ggml_view_4d(pctx, pk_full,
                pk_full->ne[0], pk_full->ne[1], n_comp, pk_full->ne[3],
                pk_full->nb[1], pk_full->nb[2], pk_full->nb[3], 0);
        ggml_tensor * pw      = ggml_new_tensor_4d(pctx, idx_w->type, idx_w->ne[0], n_probe_tps, 1, n_stream);
        ggml_tensor * pm      = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, n_comp, n_probe_tps, 1, n_stream);
        ggml_tensor * pop     = ggml_lightning_indexer(pctx, pq, pk, pw, pm);
        fused_indexer = ggml_backend_dev_supports_op(model.dev_layer(il), pop);
        ggml_free(pctx);
    }

    // 保留全部绝对位置和原 Top-K 比较次序。读层只改变掩码的应用时点。
    static const bool early_candidates = [] {
        const auto * value = std::getenv("INFERSSD_CANDIDATE_EARLY");
        return value && std::strcmp(value, "1") == 0;
    }();
    static const bool compare_candidates = [] {
        const auto * value = std::getenv("INFERSSD_VERIFY_CANDIDATES");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool early = early_candidates && candidate && il > DSV41_CANDIDATE_SOURCE &&
            fused_indexer && nt <= 8 && n_stream == 1;

    // the best n_top_k compressed positions for the queries in q (rows of w, mask)
    auto score_top_k = [&](ggml_tensor * q, ggml_tensor * w, ggml_tensor * mask, int64_t i0) {
        auto [q4, w4] = make_4d(q, w);
        q = q4;
        w = w4;

        ggml_tensor * raw   = nullptr;
        ggml_tensor * score = nullptr;
        ggml_tensor * blocks = nullptr;
        if (candidate && il != DSV41_CANDIDATE_SOURCE) {
            const int64_t start = (candidate_rows > 0 ? candidate_rows - nt : 0) + i0;
            GGML_ASSERT(candidate_blocks && start >= 0 && candidate_blocks->ne[1] >= start + q->ne[2]);
            blocks = ggml_view_2d(ctx0, candidate_blocks, candidate_blocks->ne[0], q->ne[2],
                    candidate_blocks->nb[1], start*candidate_blocks->nb[1]);
        }

        if (fused_indexer) {
            if (candidate && il == DSV41_CANDIDATE_SOURCE) {
                ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
                raw = ggml_lightning_indexer(ctx0, q, idx_k, w, ggml_fill(ctx0, mask_f16, 0.0f));
                if (mask->type != raw->type) {
                    mask = ggml_cast(ctx0, mask, raw->type);
                }
                score = ggml_add(ctx0, raw, mask);
            } else {
                ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
                if (early) {
                    // apply_candidates 会原地修改其输入，先复制到独立 F32 掩码，保留共享的可见性张量。
                    auto * work = ggml_cast(ctx0, mask_f16, GGML_TYPE_F32);
                    auto * selected = dsv41_apply_candidates(ctx0, work, blocks, DSV41_CANDIDATE_BLOCK_SIZE);
                    auto * filtered = ggml_cast(ctx0, selected, GGML_TYPE_F16);
                    cb(filtered, "idx_pre_mask", il);
                    score = ggml_lightning_indexer(ctx0, q, idx_k, w, filtered);
                    if (compare_candidates && backend_cpu && sched) {
                        auto * before = ggml_lightning_indexer(ctx0, q, idx_k, w, mask_f16);
                        auto * reference = dsv41_apply_candidates(ctx0, before, blocks, DSV41_CANDIDATE_BLOCK_SIZE);
                        dsv41_compare_f32<true>(ctx0, gf, sched, backend_cpu, score, reference, il);
                    }
                } else {
                    score = ggml_lightning_indexer(ctx0, q, idx_k, w, mask_f16);
                }
            }
            cb(score, early ? "idx_pre_score" : "idx_score", il);
        } else {
            q = ggml_permute(ctx0, q, 0, 2, 1, 3);
            ggml_tensor * k = ggml_permute(ctx0, idx_k, 0, 2, 1, 3);

            score = ggml_mul_mat(ctx0, k, q);
            score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3));

            score = ggml_relu(ctx0, score);
            score = ggml_mul(ctx0, score, w);
            score = ggml_sum_rows(ctx0, score);
            score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3));

            // the attention mask is F16 when flash attention is on, and this score is F32. the mask only
            // ever holds 0 or -inf, so widening it is exact.
            if (mask->type != score->type) {
                mask = ggml_cast(ctx0, mask, score->type);
            }

            raw = score;
            score = ggml_add(ctx0, score, mask);
            cb(score, "idx_score", il);
        }

        if (candidate) {
            if (il == DSV41_CANDIDATE_SOURCE) {
                ggml_tensor * block_scores = dsv41_candidate_block_scores(ctx0, raw, mask, DSV41_CANDIDATE_BLOCK_SIZE);
                ggml_tensor * rows = ggml_view_2d(ctx0, candidate_scores, candidate_scores->ne[0], block_scores->ne[1],
                        candidate_scores->nb[1], i0*candidate_scores->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, block_scores, rows));
            } else if (!early) {
                score = dsv41_apply_candidates(ctx0, score, blocks, DSV41_CANDIDATE_BLOCK_SIZE);
                cb(score, "idx_score_candidates", il);
            }
        }

        ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
        cb(top_k, "idx_top_k", il);
        if (!use_sparse_idx && !cparams.warmup) {
            dsv41_trace_selection(ctx0, gf, sched, backend_cpu, top_k, inp_pos, ubatch,
                    il, uint32_t(ratio), 0, n_top_k, uint32_t(ubatch.n_tokens - nt + i0));
        }

        return top_k;
    };

    const int64_t n_tile = n_stream == 1
            ? (fused_indexer ? n_tile_fused : dsv41_indexer_tile_tokens(n_comp_tile, n_idx_head, nt, /*fused=*/false))
            : nt;
    // the source's scores are complete once its last tile is scheduled; its readers take the candidates from here
    auto pick_candidates = [&]() {
        if (candidate && il == DSV41_CANDIDATE_SOURCE) {
            candidate_blocks = ggml_top_k(ctx0, candidate_scores, int(DSV41_CANDIDATE_TOPK_BLOCKS));
            cb(candidate_blocks, "idx_candidate_blocks", il);
            ggml_build_forward_expand(gf, candidate_blocks);
        }
    };

    ggml_tensor * raw_idxs = use_sparse_idx ? inp_dsv4->get_raw()->get_kq_raw_idxs() : nullptr;
    if (raw_idxs && raw_idxs_override) {
        raw_idxs = raw_idxs_override;
    }
    const int32_t n_raw    = (int32_t) inp_dsv4->get_raw()->mctx->get_n_kv();

    ggml_tensor * mask_or_vis = history.visible ? history.visible : history.mask;
    const bool mask_or_vis_ok = mask_or_vis != nullptr &&
            ((mask_or_vis->type == GGML_TYPE_I32 && ggml_is_vector(mask_or_vis) &&
              ggml_is_contiguous(mask_or_vis) && mask_or_vis->ne[0] == nt) ||
             (mask_or_vis->type == GGML_TYPE_F16 && mask_or_vis->ne[0] == n_comp &&
              mask_or_vis->ne[1] == nt && mask_or_vis->ne[2] == 1 && mask_or_vis->ne[3] == 1));
    if (!candidate && use_sparse_idx && n_stream == 1 && fused_indexer && raw_idxs != nullptr &&
            mask_or_vis_ok &&
            idx_q->type == GGML_TYPE_F32 && idx_w->type == GGML_TYPE_F32 &&
            idx_q->ne[3] == 1 && idx_k->ne[1] == 1 && idx_k->ne[3] == 1 &&
            idx_w->ne[1] == nt && idx_w->ne[2] == 1 && idx_w->ne[3] == 1 &&
            raw_idxs->ne[0] > 0 && raw_idxs->ne[1] == nt && raw_idxs->ne[2] == 1 && raw_idxs->ne[3] == 1 &&
            n_top_k > 0 && n_top_k <= n_comp && n_raw >= 0 && n_tile_fused > 0 &&
            nt <= INT32_MAX && n_comp <= INT32_MAX && n_top_k <= INT32_MAX && n_tile_fused <= INT32_MAX) {
        ggml_backend_dev_t dev = model.dev_layer(il);
        bool use_tiled_select = false;
        if (dev) {
            alignas(GGML_MEM_ALIGN) char buf[16 * 1024];
            ggml_init_params p = { sizeof(buf), buf, true };
            ggml_context * pctx = ggml_init(p);
            ggml_tensor * pq  = ggml_new_tensor_3d(pctx, idx_q->type, idx_q->ne[0], idx_q->ne[1], nt);
            ggml_tensor * pk  = ggml_new_tensor_3d(pctx, idx_k->type, idx_k->ne[0], 1, n_comp);
            ggml_tensor * pw  = ggml_new_tensor_2d(pctx, idx_w->type, idx_w->ne[0], nt);
            ggml_tensor * pm  = mask_or_vis->type == GGML_TYPE_I32
                    ? ggml_new_tensor_1d(pctx, GGML_TYPE_I32, nt)
                    : ggml_new_tensor_2d(pctx, GGML_TYPE_F16, n_comp, nt);
            ggml_tensor * pe  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, raw_idxs->ne[0], nt);
            ggml_tensor * pop = ggml_lightning_indexer_select(
                    pctx, pq, pk, pw, pm, nullptr, pe,
                    (int32_t) n_top_k, (int32_t) n_comp, n_raw,
                    0, (int32_t) n_tile_fused);
            use_tiled_select = ggml_backend_dev_supports_op(dev, pop);
            ggml_free(pctx);
        }
        if (use_tiled_select) {
            ggml_tensor * result = ggml_lightning_indexer_select(
                    ctx0, idx_q, idx_k, idx_w, mask_or_vis, nullptr, raw_idxs,
                    (int32_t) n_top_k, (int32_t) n_comp, n_raw,
                    0, (int32_t) n_tile_fused);
            cb(result, "comp_top_k_idx", il);
            return result;
        }
    }

    if (n_tile >= nt) {
        ggml_tensor * top_k = score_top_k(idx_q, idx_w, history.mask, 0);
        ggml_tensor * result = nullptr;
        if (use_sparse_idx) {
            GGML_ASSERT(raw_idxs != nullptr);
            result = ggml_top_k_idx(ctx0, top_k, history.mask, nullptr, nullptr, raw_idxs,
                    (int32_t) history.mask->ne[0], n_raw);
            cb(result, "comp_top_k_idx", il);
        } else {
            result = build_top_k_mask(history.mask, top_k, "comp_top_k_mask", il);
        }
        pick_candidates();
        return result;
    }

    // Materialize the compact [nt] visibility counts on the layer's device once so each tile builds
    // its own [n_comp, n] row mask via ggml_row_mask and the full [n_comp, nt] mask is
    // never referenced in gf or allocated in VRAM.
    ggml_tensor * kq_visible = history.visible ? ggml_cont(ctx0, history.visible) : nullptr;
    ggml_tensor * kq_mask    = history.mask;
    std::vector<ggml_tensor *> out_tree;
    for (int64_t i0 = 0; i0 < nt; i0 += n_tile) {
        const int64_t n = std::min(n_tile, nt - i0);

        ggml_tensor * q = ggml_view_3d(ctx0, idx_q, idx_q->ne[0], idx_q->ne[1], n,
                idx_q->nb[1], idx_q->nb[2], i0*idx_q->nb[2]);
        ggml_tensor * w = ggml_view_2d(ctx0, idx_w, idx_w->ne[0], n,
                idx_w->nb[1], i0*idx_w->nb[1]);
        ggml_tensor * mask = nullptr;
        if (kq_visible) {
            ggml_tensor * vis_slice = ggml_view_1d(ctx0, kq_visible, n, i0*kq_visible->nb[0]);
            mask = ggml_row_mask(ctx0, vis_slice, kq_mask->type, n_comp, 1);
        } else {
            mask = ggml_view_4d(ctx0, kq_mask, kq_mask->ne[0], n, 1, 1,
                    kq_mask->nb[1], n*kq_mask->nb[1], n*kq_mask->nb[1], i0*kq_mask->nb[1]);
        }

        ggml_tensor * top_k = score_top_k(q, w, mask, i0);
        ggml_tensor * tile  = nullptr;
        if (use_sparse_idx) {
            GGML_ASSERT(raw_idxs != nullptr);
            ggml_tensor * raw_slice = ggml_view_4d(ctx0, raw_idxs, raw_idxs->ne[0], n, 1, 1,
                    raw_idxs->nb[1], n*raw_idxs->nb[1], n*raw_idxs->nb[1], i0*raw_idxs->nb[1]);
            tile = ggml_top_k_idx(ctx0, top_k, mask, nullptr, nullptr, raw_slice,
                    (int32_t) mask->ne[0], n_raw);
            cb(tile, "comp_top_k_idx", il);
        } else {
            tile = build_top_k_mask(mask, top_k, "comp_top_k_mask", il);
        }
        // finish this tile before the next one starts, so only one tile's mask/scores/top-k are live
        ggml_build_forward_expand(gf, tile);
        dsv41_concat_tree_push(ctx0, gf, out_tree, tile);
    }

    ggml_tensor * out = dsv41_concat_tree_finish(ctx0, gf, out_tree);
    pick_candidates();
    return out;
}

// DeepSeek-V4.1 attention: a sliding window of raw KV, plus, where the layer uses one, the
// compressed positions the indexer picked, concatenated into a single masked attention.
//
// Only a source layer compresses. The layers after it read the same rows, which the KV cache
// hands them through the reuse callback, so a reader builds no compressor at all.
void llm_build_deepseek41::publish_owned_history_v41(
        llm_graph_input_dsv4 * inp_dsv4,
        const llm_graph_input_dsv4::comp_input & inp_comp,
        ggml_tensor * full_norm,
        bool use_csa,
        int64_t ratio,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const llama_dsv4_comp_state * comp_state = use_csa
        ? inp_dsv4->mctx->get_csa_state()
        : inp_dsv4->mctx->get_hca_state();

    ggml_tensor * state_kv = build_lora_mm(layer.attn_comp_wkv, full_norm);
    cb(state_kv, "comp_state_kv", il);

    // At ratio 1 there is nothing to pool and the file carries no gate. The softmax below then
    // runs over a single element and returns 1.0 whatever the score holds, so the values reach
    // the cache unweighted, which is what a plain projection means.
    ggml_tensor * state_score = layer.attn_comp_wgate
        ? build_lora_mm(layer.attn_comp_wgate, full_norm)
        : state_kv;
    cb(state_score, "comp_state_score", il);

    if (inp_comp.delta_src_idxs && state_kv->ne[1] == n_tokens && state_score->ne[1] == n_tokens &&
            comp_state->build_delta_snapshot(ctx0, gf, state_kv, state_score, inp_comp.delta_src_idxs, il)) {
        ++res->dsv4_delta_owners;
    }

    const dsv41_state_tensors restored = dsv41_build_state_restore(ctx0, inp_comp, comp_state, il);

    ggml_tensor * base_kv = dsv41_view_2d(
            ctx0, restored.kv, restored.kv->ne[0], comp_state->get_n_rows(), 0);
    ggml_tensor * base_score = dsv41_view_2d(
            ctx0, restored.score, restored.score->ne[0], comp_state->get_n_rows(), 0);

    ggml_tensor * source_kv    = ggml_concat(ctx0, base_kv,    state_kv,    1);
    ggml_tensor * source_score = ggml_concat(ctx0, base_score, state_score, 1);

    // the indexer reads the latent before it is rotated, so ask for both forms at once
    ggml_tensor * latent_pre = nullptr;

    ggml_tensor * latent = build_compressed_kv_from_state(
            source_kv,
            source_score,
            inp_comp.state_read_idxs,
            inp_comp.state_write_pos,
            layer.attn_comp_norm,
            ratio,
            n_embd_head,
            "comp_kv",
            il,
            &latent_pre);

    if (hparams.dsv41_owns_index_k(il)) {
        const int64_t n_idx_head_dim  = hparams.indexer_head_size;
        const int64_t n_idx_head_rope = hparams.n_rot();

        ggml_tensor * idx_k = build_lora_mm(layer.indexer_attn_k, latent_pre);
        idx_k = build_norm(idx_k, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
        idx_k = ggml_rope_ext(ctx0, idx_k, inp_comp.state_write_pos, nullptr, n_idx_head_rope,
                rope_type, n_ctx_orig, hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
                dsv41_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
        idx_k = ggml_rope_set_offset(idx_k, n_idx_head_dim - n_idx_head_rope);
        cb(idx_k, "idx_k_new", il);

        if (inp_dsv4->get_lid().k_rot) {
            idx_k = llama_mul_mat_hadamard(ctx0, idx_k, inp_dsv4->get_lid().k_rot);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid()->cpy_k(
                    ctx0, idx_k, inp_comp.state_write_idxs, il));
    }

    if (inp_dsv4->get_csa().k_rot) {
        latent = llama_mul_mat_hadamard(ctx0, latent, inp_dsv4->get_csa().k_rot);
        cb(latent, "comp_kv_rot", il);
    }

    ggml_build_forward_expand(gf, inp_dsv4->mctx->get_csa()->cpy_k(
                ctx0, latent, inp_comp.state_write_idxs, il));

    // carry whatever did not complete a row into the next ubatch
    ggml_tensor * snapshot_kv    = ggml_concat(ctx0, restored.kv,    state_kv,    1);
    ggml_tensor * snapshot_score = ggml_concat(ctx0, restored.score, state_score, 1);

    const dsv41_state_tensors snapshot = dsv41_build_state_snapshot(
            ctx0, inp_comp, comp_state, snapshot_kv, snapshot_score, il);
    if (snapshot.kv != nullptr) {
        ggml_build_forward_expand(gf, snapshot.kv);
    }
    if (snapshot.score != nullptr) {
        ggml_build_forward_expand(gf, snapshot.score);
    }

    ggml_tensor * persist_kv    = ggml_get_rows(ctx0, state_kv,    inp_comp.state_persist_src_idxs);
    ggml_tensor * persist_score = ggml_get_rows(ctx0, state_score, inp_comp.state_persist_src_idxs);

    ggml_build_forward_expand(gf, comp_state->cpy_kv(
                ctx0, persist_kv, inp_comp.state_persist_dst_idxs, il));
    ggml_build_forward_expand(gf, comp_state->cpy_score(
                ctx0, persist_score, inp_comp.state_persist_dst_idxs, il));
}

ggml_tensor * llm_build_deepseek41::build_raw_write_v41(
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * full_norm,
        ggml_tensor * inp_pos,
        int il,
        uint32_t raw_start) const {
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    const auto & layer = model.layers[il];
    const auto batch_rows = static_cast<uint32_t>(inp_pos->ne[0]);
    const auto full_rows  = static_cast<uint32_t>(full_norm->ne[1]);
    GGML_ASSERT(raw_start + full_rows == batch_rows);
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const rope_cfg rc = layer_rope_cfg(il);
    ggml_tensor * full_pos = raw_start ? ggml_view_1d(ctx0, inp_pos, full_rows, raw_start*inp_pos->nb[0]) : inp_pos;
    ggml_tensor * kv = build_lora_mm(layer.wkv, full_norm);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, full_rows);
    kv = ggml_rope_ext(ctx0, kv, full_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    kv = ggml_rope_set_offset(kv, n_embd_head - n_embd_head_rope);
    cb(kv, "kv", il);
    ggml_tensor * k_rot = inp_attn->self_k_rot;
    if (k_rot) {
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }
    ggml_build_forward_expand(gf, kv);
    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;
    auto * raw_slots = inp_attn->get_k_idxs();
    if (raw_start) {
        GGML_ASSERT(raw_slots->ne[0] == batch_rows && raw_slots->type == GGML_TYPE_I64);
        auto * skipped = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, kv->type, kv->ne[0], kv->ne[1], raw_start), 0.0f);
        auto * skipped_slots = ggml_view_1d(ctx0, raw_slots, raw_start, 0);
        ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, skipped, skipped_slots, il));
        raw_slots = ggml_view_1d(ctx0, raw_slots, full_rows, raw_start*raw_slots->nb[0]);
    }
    ggml_tensor * out = mctx_raw->cpy_k(ctx0, kv, raw_slots, il);
    ggml_build_forward_expand(gf, out);
    return out;
}

ggml_tensor * llm_build_deepseek41::build_attention_v41(
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * full_norm,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il,
        uint32_t raw_start,
        bool skip_owner_publish) const {
    const bool final_query_only = full_norm != cur;
    const auto batch_rows = static_cast<uint32_t>(inp_pos->ne[0]);
    const auto full_rows = static_cast<uint32_t>(full_norm->ne[1]);
    const auto query_rows = static_cast<uint32_t>(cur->ne[1]);
    const auto query_start = batch_rows - query_rows;
    GGML_ASSERT(raw_start == 0 || (final_query_only && raw_start + full_rows == batch_rows));
    auto * full_pos = raw_start ? ggml_view_1d(ctx0, inp_pos, full_rows, raw_start*inp_pos->nb[0]) : inp_pos;
    const auto query_columns = [&](ggml_tensor * t) {
        auto * result = dsv41_tail::query_columns(ctx0, t, {0, batch_rows}, {query_start, batch_rows});
        GGML_ASSERT(result != nullptr);
        return result;
    };
    const auto tail_rows = [&](ggml_tensor * t, uint32_t count) {
        const auto rows = static_cast<uint32_t>(t->ne[1]);
        GGML_ASSERT(count > 0 && count <= rows && t->ne[2] == 1 && t->ne[3] == 1);
        if (count == rows) {
            return t;
        }
        GGML_ASSERT(t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32 ||
                    t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64);
        return ggml_view_2d(ctx0, t, t->ne[0], count, t->nb[1], (rows - count)*t->nb[1]);
    };
    if (final_query_only) {
        GGML_ASSERT(query_rows >= 1 && query_rows <= full_rows);
        inp_pos = ggml_view_1d(ctx0, inp_pos, query_rows, query_start*inp_pos->nb[0]);
    }
    const bool full_query_projection = final_query_only && query_rows == 2;
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t nt               = cur->ne[1];
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % hparams.dsv4_o_group_count == 0);

    const rope_cfg rc = layer_rope_cfg(il);

    // Query. V4 normalizes again after wq_b; V4.1 normalizes only the low rank part.
    ggml_tensor * qr = build_lora_mm(layer.wq_a, full_query_projection ? full_norm : cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr", il);

    // Within a single causal KV transaction, multiple query microbatches share one
    // expert dispatch. Keep the low-rank projection for the indexer, never a full
    // expanded Q across tiles. Sparse-index kernels negotiate their own shapes.
    static const long requested_rows = []() -> long {
        const char * value = std::getenv("INFERSSD_ATTN_UBATCH");
        if (!value) { return 0; }
        char * end = nullptr;
        const long rows = std::strtol(value, &end, 10);
        return end != value && *end == 0 && rows > 0 ? rows : 0;
    }();
    const bool tiled = requested_rows >= int64_t(hparams.n_swa) && requested_rows > 0 && requested_rows < nt &&
            cpu_sink_prefill && !cpu_sink_decode && cparams.flash_attn && cparams.causal_attn &&
            cparams.n_seq_max == 1 && !full_query_projection && !inp_attn->get_kq_raw_idxs() &&
            inp_attn->get_kq_mask() && inp_attn->get_kq_mask()->ne[3] == 1;
    const auto project_q = [&](ggml_tensor * low, ggml_tensor * pos, int64_t rows) {
        auto * proj = build_lora_mm(layer.wq_b, low);
        proj = ggml_reshape_3d(ctx0, proj, n_embd_head, n_head, rows);
        proj = ggml_rope_ext(ctx0, proj, pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
                rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
        proj = ggml_rope_set_offset(proj, n_embd_head - n_embd_head_rope);
        cb(proj, "q", il);
        return proj;
    };
    ggml_tensor * q = tiled ? nullptr : project_q(qr, full_query_projection ? full_pos : inp_pos,
                                                   full_query_projection ? full_rows : nt);

    // the sliding window KV, which every layer keeps for itself
    ggml_tensor * kv = build_lora_mm(layer.wkv, full_norm);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, full_rows);
    kv = ggml_rope_ext(ctx0, kv, full_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    kv = ggml_rope_set_offset(kv, n_embd_head - n_embd_head_rope);
    cb(kv, "kv", il);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    ggml_tensor * out = nullptr;
    const auto query_tiles = [&](ggml_tensor * keys, ggml_tensor * raw, ggml_tensor * comp, int64_t limit) {
        auto * rot = inp_attn->self_k_rot;
        GGML_ASSERT(tiled && qr->ne[1] == nt && inp_pos->ne[0] == nt && keys->ne[3] == 1);
        std::vector<ggml_tensor *> parts;
        for (uint32_t begin = 0; begin < query_rows;) {
            // Balance the last two query tiles. A tiny tail can otherwise
            // trigger a different split-K reduction in quantized Q projection.
            const uint32_t left = query_rows - begin;
            const uint32_t width = uint32_t(requested_rows);
            const uint32_t count = left <= width ? left : left - width < width ? (left + 1) / 2 : width;
            const uint32_t end = begin + count;
            const auto columns = [&](ggml_tensor * t) {
                auto * view = dsv41_tail::query_columns(ctx0, t, {0, query_rows}, {begin, end});
                GGML_ASSERT(view);
                return view;
            };
            auto * pos = ggml_view_1d(ctx0, inp_pos, count, begin*inp_pos->nb[0]);
            auto * qt = project_q(columns(qr), pos, count);
            if (rot) { qt = llama_mul_mat_hadamard(ctx0, qt, rot); }
            auto * mask = columns(raw);
            if (comp) {
                mask = ggml_concat(ctx0, mask, columns(comp), 0);
                cb(mask, "kq_mask", il);
            }
            auto * piece = build_attn_mha(qt, keys, keys, nullptr, mask, layer.attn_sinks,
                    nullptr, limit, kq_scale, il);
            if (rot) { piece = llama_mul_mat_hadamard(ctx0, piece, rot); }
            cb(piece, comp ? "attn_out_raw" : "attn_raw", il);
            // Keep the full output projection geometry: changing the column
            // count of the grouped matmul can change the reduction order.
            ggml_build_forward_expand(gf, piece);
            parts.push_back(piece);
            begin = end;
        }
        if (il == 0) {
            LLAMA_LOG_INFO("[ssd_attn_window] expert_rows=%u query_rows=%ld pieces=%zu ranks=%lld\n",
                query_rows, requested_rows, parts.size(), (long long) n_expert_used);
        }
        // Balanced joins preserve token order without repeatedly copying the leading rows.
        while (parts.size() > 1) {
            size_t dst = 0;
            for (size_t i = 0; i < parts.size(); i += 2) {
                parts[dst++] = i + 1 < parts.size() ? ggml_concat(ctx0, parts[i], parts[i + 1], 1) : parts[i];
            }
            parts.resize(dst);
        }
        return build_attention_tail(parts.front(), inp_pos, nt, il);
    };

    if (ratio == 0) {
        if (tiled) {
            if (inp_attn->self_k_rot) { kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot); }
            const auto * raw = inp_attn->mctx;
            ggml_build_forward_expand(gf, raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));
            return query_tiles(raw->get_k(ctx0, il), inp_attn->get_kq_mask(), nullptr, 0);
        }
        // no compressed stream, so this layer sees only its own window
        out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks, kq_scale, il);

        return build_attention_tail(out, inp_pos, nt, il);
    }

    // The plan slot follows the ratio, since a plan encodes how many tokens make a row. The rows
    // themselves always live in the CSA cache, and the index keys in the indexer cache, whichever
    // plan produced them.
    const bool use_csa = (uint32_t) ratio == inp_dsv4->mctx->get_csa_state()->get_ratio();

    const auto & inp_comp = use_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();

    const compressed_query_view history{inp_comp.kq_mask, inp_comp.kq_visible};
    GGML_ASSERT(history.mask && "a compressed layer needs a plan for its ratio");

    if (!skip_owner_publish && hparams.dsv41_is_kv_source(il) && inp_comp.state_pos) {
        publish_owned_history_v41(inp_dsv4, inp_comp, full_norm, use_csa, ratio, il);
    }

    // an index source picks the positions; the layers in between reuse what it picked
    ggml_tensor * top_k_mask = nullptr;
    int64_t n_top_k = 0;
    if (hparams.dsv41_is_index_source(il)) {
        compressed_query_view qhist = history;
        if (final_query_only) {
            ggml_tensor * qmask = query_columns(history.mask);
            GGML_ASSERT(qmask != nullptr);
            ggml_tensor * qvis = nullptr;
            if (history.visible) {
                GGML_ASSERT(history.visible->ne[0] == (int64_t) batch_rows);
                qvis = ggml_view_1d(ctx0, history.visible, query_rows, query_start*history.visible->nb[0]);
            }
            qhist = {qmask, qvis};
        }
        ggml_tensor * qr_idx = qr;
        if (final_query_only && (uint32_t) qr->ne[1] != query_rows) {
            qr_idx = tail_rows(qr, query_rows);
        }
        ggml_tensor * raw_idxs_query = nullptr;
        if (sparse_idx_sources[il]) {
            ggml_tensor * raw_idxs_all = inp_attn->get_kq_raw_idxs();
            if (raw_idxs_all) {
                GGML_ASSERT(raw_idxs_all->ne[1] == (int64_t) batch_rows && raw_idxs_all->ne[2] == 1 && raw_idxs_all->ne[3] == 1);
                if (final_query_only) {
                    GGML_ASSERT(raw_idxs_all->type == GGML_TYPE_I32 &&
                                raw_idxs_all->nb[0] == ggml_type_size(GGML_TYPE_I32));
                    raw_idxs_query = ggml_view_2d(ctx0, raw_idxs_all, raw_idxs_all->ne[0], query_rows,
                            raw_idxs_all->nb[1], query_start*raw_idxs_all->nb[1]);
                } else {
                    raw_idxs_query = raw_idxs_all;
                }
            }
        }
        top_k_mask = build_indexer_mask(inp_dsv4, qhist, qr_idx, cur, inp_pos, &n_top_k, sparse_idx_sources[il], il, raw_idxs_query);
        if (sparse_idx_sources[il] && !cparams.warmup) {
            dsv41_trace_selection(ctx0, gf, sched, backend_cpu, top_k_mask, inp_pos, ubatch,
                    il, hparams.dsv4_compress_ratios[il], inp_attn->mctx->get_n_kv(), n_top_k, query_start);
        }
        top_k_masks[il]  = top_k_mask;
        top_k_counts[il] = n_top_k;
        top_k_rows[il]   = (int64_t) cur->ne[1];
        if (il == DSV41_CANDIDATE_SOURCE && candidate_blocks != nullptr) {
            candidate_rows = (int64_t) cur->ne[1];
        }
    } else if (hparams.dsv41_topk_source[il] >= 0) {
        // the positions of a source's selection are rows of its compressed stream, so a reader may only take
        // them when it reads a stream of the same ratio from the same KV source
        const int32_t source = hparams.dsv41_topk_source[il];
        GGML_ASSERT(source >= 0 && source < il && hparams.dsv41_is_index_source(source));
        GGML_ASSERT(hparams.dsv4_compress_ratios[source] == hparams.dsv4_compress_ratios[il]);
        GGML_ASSERT(hparams.dsv41_kv_source[il] == hparams.dsv41_kv_source[source]);
        top_k_mask = top_k_masks[source];
        n_top_k    = top_k_counts[source];
        GGML_ASSERT(top_k_mask != nullptr && "an index source must be built before its readers");
        const int64_t source_rows = top_k_rows[source];
        if (source_rows != (int64_t) query_rows) {
            GGML_ASSERT(source_rows > (int64_t) query_rows && final_query_only);
            ggml_tensor * sliced = dsv41_tail::query_columns(ctx0, top_k_mask,
                    {0, (uint32_t) source_rows}, {(uint32_t)(source_rows - query_rows), (uint32_t) source_rows});
            GGML_ASSERT(sliced != nullptr);
            top_k_mask = sliced;
        }
        if (top_k_mask->type == GGML_TYPE_I32) {
            GGML_ASSERT(inp_attn->get_kq_raw_idxs() != nullptr);
            GGML_ASSERT(top_k_mask->ne[0] == n_top_k + inp_attn->get_kq_raw_idxs()->ne[0] &&
                        top_k_mask->ne[1] == (int64_t) query_rows &&
                        top_k_mask->ne[2] == history.mask->ne[2] &&
                        top_k_mask->ne[3] == history.mask->ne[3]);
        } else {
            GGML_ASSERT(top_k_mask->ne[0] == history.mask->ne[0] && top_k_mask->ne[1] == (int64_t) query_rows &&
                        top_k_mask->ne[2] == history.mask->ne[2] && top_k_mask->ne[3] == history.mask->ne[3]);
        }
    }

    ggml_tensor * k_rot = inp_attn->self_k_rot;
    if (k_rot) {
        if (!tiled) { q = llama_mul_mat_hadamard(ctx0, q, k_rot); }
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    if (!tiled) { ggml_build_forward_expand(gf, q); }
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;

    auto * raw_slots = inp_attn->get_k_idxs();
    if (raw_start) {
        GGML_ASSERT(raw_slots->ne[0] == batch_rows && raw_slots->type == GGML_TYPE_I64);
        // Dense CPU attention can evaluate masked columns; keep skipped slots finite until commit prunes them.
        auto * skipped = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, kv->type, kv->ne[0], kv->ne[1], raw_start), 0.0f);
        auto * skipped_slots = ggml_view_1d(ctx0, raw_slots, raw_start, 0);
        ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, skipped, skipped_slots, il));
        raw_slots = ggml_view_1d(ctx0, raw_slots, full_rows, raw_start*raw_slots->nb[0]);
    }
    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, raw_slots, il));

    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);
    cb(raw_k, "raw_k", il);

    ggml_tensor * comp_k = inp_dsv4->mctx->get_csa()->get_k(ctx0, il);

    const int64_t n_comp = history.mask->ne[0];
    GGML_ASSERT(n_comp > 0);
    GGML_ASSERT(n_comp <= comp_k->ne[2]);

    comp_k = ggml_view_4d(ctx0, comp_k,
            comp_k->ne[0], comp_k->ne[1], n_comp, comp_k->ne[3],
            comp_k->nb[1], comp_k->nb[2], comp_k->nb[3], 0);
    cb(comp_k, "comp_k", il);

    static const int64_t gather_limit = []() -> int64_t {
        const auto * option = std::getenv("INFERSSD_SPARSE_ROWS");
        if (!option || !*option) { return 0; }
        char * end = nullptr;
        const auto limit = std::strtol(option, &end, 10);
        return *end == '\0' && limit > 0 && limit <= 32 ? limit : 0;
    }();
    static const int64_t gather_min_history = []() -> int64_t {
        const auto * option = std::getenv("INFERSSD_GATHER_MIN_HISTORY");
        if (!option || !*option) { return 0; }
        char * end = nullptr;
        const auto floor = std::strtoll(option, &end, 10);
        return *end == '\0' && floor > 0 && floor <= INT32_MAX ? floor : 0;
    }();
    const auto host_kv = [](const ggml_tensor * t) {
        const auto * base = t->view_src ? t->view_src : t;
        return base->buffer && ggml_backend_buffer_is_host(base->buffer) &&
                !ggml_backend_tensor_is_ssd_kv(base);
    };
    auto * original_ids = top_k_mask;
    ggml_tensor * k_all = nullptr;
    if (gather_limit && batch_rows <= gather_limit && !final_query_only && !tiled &&
            top_k_mask && top_k_mask->ne[1] == nt && host_kv(comp_k) && backend_cpu && sched) {
        const bool gather_raw = host_kv(raw_k);
        const auto packed = dsv41_sparse::select(ctx0, raw_k, comp_k, top_k_mask, gather_raw, gather_min_history);
        if (packed.rows) {
            cb(packed.rows, "sparse_k", il);
            cb(packed.ids, "sparse_ids", il);
            ggml_backend_sched_set_tensor_backend(sched, packed.rows, backend_cpu);
            ggml_backend_sched_set_tensor_backend(sched, packed.ids, backend_cpu);
            top_k_mask = packed.ids;
            k_all = gather_raw ? packed.rows : ggml_concat(ctx0, raw_k, packed.rows, 2);
            if (!gather_raw) { cb(k_all, "k_split", il); }
        }
    }
    if (!k_all) {
        k_all = ggml_concat(ctx0, raw_k, comp_k, 2);
        cb(k_all, "k_all", il);
    }
    if (full_query_projection) {
        q = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], nt, q->nb[1], q->nb[2], (query_start - raw_start)*q->nb[2]);
    }

    ggml_tensor * kq_mask  = nullptr;
    int64_t       n_kv_max = 0;
    if (top_k_mask && top_k_mask->type == GGML_TYPE_I32) {
        kq_mask  = top_k_mask;
        n_kv_max = top_k_mask->ne[0];
        cb(kq_mask, "kq_mask_idx", il);
    } else {
        ggml_tensor * raw_mask  = inp_attn->get_kq_mask();
        ggml_tensor * comp_mask = top_k_mask ? top_k_mask : history.mask;
        if (final_query_only) {
            raw_mask = query_columns(raw_mask);
            if (!top_k_mask) { comp_mask = query_columns(comp_mask); }
        }

        n_kv_max = top_k_mask
            ? std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + n_top_k
            : 0;
        if (tiled) {
            return query_tiles(k_all, raw_mask, comp_mask, n_kv_max);
        }
        kq_mask = ggml_concat(ctx0, raw_mask, comp_mask, 0);
        cb(kq_mask, "kq_mask", il);
    }

    out = build_attn_mha(q, k_all, k_all, nullptr, kq_mask, layer.attn_sinks,
            nullptr, n_kv_max, kq_scale, il);
    static const bool verify_gather = [] {
        const auto * value = std::getenv("INFERSSD_VERIFY_SPARSE_ROWS");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (verify_gather && original_ids != top_k_mask) {
        // 诊断图共享同一份 Q、KV 和路由。对照支路只产生一致性记录，不参与模型输出。
        auto * full = ggml_concat(ctx0, raw_k, comp_k, 2);
        cb(full, "k_reference", il);
        auto * reference = build_attn_mha(q, full, full, nullptr, original_ids, layer.attn_sinks,
                nullptr, n_kv_max, kq_scale, il);
        dsv41_compare_f32<false>(ctx0, gf, sched, backend_cpu, out, reference, il);
    }
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_out_raw", il);

    return build_attention_tail(out, inp_pos, nt, il);
}

llm_build_deepseek41::llm_build_deepseek41(const llama_model & model, const llm_graph_params & params, no_build) :
    llm_graph_context(params), model(model) {}

llm_build_deepseek41::llm_build_deepseek41(const llama_model & model, const llm_graph_params & params) :
    llm_build_deepseek41(model, params, no_build{}) {
    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    const auto last_layer = n_layer - 1;
    const char * trim = std::getenv("INFERSSD_P02_FINAL_QUERY");
    const char * no_reuse = std::getenv("LLAMA_GRAPH_REUSE_DISABLE");
    const bool final_shared_pair = trim && std::strcmp(trim, "3") == 0;
    const uint32_t final_query_rows = !trim ? 0 : std::strcmp(trim, "1") == 0 ? 1 :
        (std::strcmp(trim, "2") == 0 || final_shared_pair) ? 2 : 0;
    const bool final_sink_prefill = final_shared_pair && params.cpu_sink_prefill && !params.cpu_sink_decode &&
        !params.cpu_sink_prefill_hint && model.n_gpu_layers() == 0;
    const bool final_query_only = final_query_rows != 0 && no_reuse && std::atoi(no_reuse) != 0 &&
        last_layer >= 0 && n_tokens > final_query_rows && n_outputs == 1 && cparams.causal_attn && !cparams.warmup &&
        (!params.cpu_sink_runtime || final_sink_prefill) && !cparams.embeddings && !cparams.embeddings_nextn &&
        std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool enabled) { return enabled; }) &&
        params.samplers.empty() && ubatch.token && ubatch.batch_idx && ubatch.n_seqs_unq == 1 && ubatch.n_pos == 1 &&
        ubatch.output && ubatch.output[n_tokens - 1] && inp_pos->ne[0] == n_tokens &&
        hparams.dsv4_compress_ratios[last_layer] > 0 && !hparams.dsv41_is_kv_source(last_layer) &&
        !hparams.dsv41_is_index_source(last_layer);
    if (trim && std::strcmp(trim, "1") == 0 && n_tokens > 1) {
        LLAMA_LOG_INFO("[final_query_admission] rows=%lld outputs=%lld admitted=%d no_reuse=%d causal=%d warmup=%d sink=%d emb=%d nextn=%d layer_emb=%d samplers=%zu token=%d batch_idx=%d seqs=%u n_pos=%u pos_rows=%lld final=%d ratio=%lld owner=%d index=%d\n",
            (long long)n_tokens, (long long)n_outputs, int(final_query_only), no_reuse ? std::atoi(no_reuse) : 0,
            int(cparams.causal_attn), int(cparams.warmup), int(params.cpu_sink_runtime != nullptr),
            int(cparams.embeddings), int(cparams.embeddings_nextn),
            int(std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool value) { return value; })),
            params.samplers.size(), int(ubatch.token != nullptr), int(ubatch.batch_idx != nullptr), ubatch.n_seqs_unq, ubatch.n_pos,
            (long long)inp_pos->ne[0], int(ubatch.output && ubatch.output[n_tokens - 1]),
            (long long)hparams.dsv4_compress_ratios[last_layer], int(hparams.dsv41_is_kv_source(last_layer)),
            int(hparams.dsv41_is_index_source(last_layer)));
    }
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    const char * multi = std::getenv("INFERSSD_P02_MULTI_LAYERS");
    const uint32_t multi_rows = hparams.n_swa + 1u; // two queries; the first needs SWA-1 predecessors
    const auto c1_reader = [&](int il) {
        return hparams.dsv4_compress_ratios[il] == 1 && !hparams.dsv41_is_kv_source(il) &&
            !hparams.dsv41_is_index_source(il) && model.engram_index(il) < 0;
    };
    const bool multi_out_last = n_tokens >= 2 && n_outputs == 1 && ubatch.output && ubatch.output[n_tokens - 1];
    const bool multi_out_none = n_outputs == 0;
    bool multi_layers = multi && std::strcmp(multi, "1") == 0 &&
        (!trim || std::strcmp(trim, "0") == 0) && params.graph_reuse_disabled &&
        model.n_gpu_layers() == 0 && (!params.cpu_sink_runtime || (params.cpu_sink_prefill &&
            !params.cpu_sink_decode && !params.cpu_sink_prefill_hint)) &&
        last_layer >= 2 && hparams.n_swa == 128 && n_tokens >= 2 && (multi_out_last || multi_out_none) &&
        cparams.n_seq_max == 1 && cparams.causal_attn && !cparams.warmup && !cparams.embeddings &&
        !cparams.embeddings_nextn && params.samplers.empty() &&
        std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool enabled) { return enabled; }) &&
        c1_reader(last_layer - 1) && c1_reader(last_layer) && hparams.dsv41_topk_source[last_layer] >= 0 &&
        ubatch.token && !ubatch.embd && ubatch.pos && ubatch.batch_idx && ubatch.n_seq_id && ubatch.n_seqs_unq == 1 &&
        ubatch.n_pos == 1 && inp_pos->ne[0] == n_tokens &&
        inp_attn->mctx->get_n_write() == n_tokens;
    if (multi_layers) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool out_ok = multi_out_last ? (bool(ubatch.output[i]) == (i == n_tokens - 1)) :
                (!ubatch.output || !ubatch.output[i]);
            if (ubatch.pos[i] != ubatch.pos[0] + i || ubatch.batch_idx[i] != ubatch.batch_idx[0] + i ||
                    ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != ubatch.seq_id[0][0] || !out_ok) {
                multi_layers = false;
                break;
            }
        }
    }
    // Request-level tail clipping of layers [req_first, last] (INFERSSD_P02_REQUEST_LAYERS=20|32|38...).
    // Needs the end position of the request prefill, a single contiguous causal text sequence, the CPU
    // path and disabled graph reuse. Allowed only when the online multi-layer mode and final-query mode are off.
    const char * req_env = std::getenv("INFERSSD_P02_REQUEST_LAYERS");
    int req_first = -1;
    if (req_env && req_env[0]) {
        const int v = std::atoi(req_env);
        if (v >= 20 && v <= last_layer) {
            req_first = v;
        }
    }
    const char * req_gpu_env = std::getenv("INFERSSD_P02_REQUEST_GPU");
    const bool req_gpu = req_gpu_env && req_gpu_env[0] == '1';
    bool request_layers = req_first >= 0 && !multi_layers &&
        (!trim || std::strcmp(trim, "0") == 0) && params.graph_reuse_disabled &&
        (req_gpu || model.n_gpu_layers() == 0) && (!params.cpu_sink_runtime || (params.cpu_sink_prefill &&
            !params.cpu_sink_decode)) &&
        last_layer >= 20 && hparams.n_swa > 0 && n_tokens >= 2 && (multi_out_last || multi_out_none) &&
        cparams.n_seq_max == 1 && cparams.causal_attn && !cparams.warmup && !cparams.embeddings &&
        !cparams.embeddings_nextn && params.samplers.empty() &&
        ubatch.token && !ubatch.embd && ubatch.pos && ubatch.batch_idx && ubatch.n_seq_id && ubatch.n_seqs_unq == 1 &&
        ubatch.n_pos == 1 && inp_pos->ne[0] == n_tokens &&
        inp_attn->mctx->get_n_write() == n_tokens &&
        params.prefill_end_pos > 0 && params.prefill_end_pos >= (llama_pos)(ubatch.pos[0] + n_tokens) &&
        hparams.dsv4_compress_ratios[last_layer] == 1 && !hparams.dsv41_is_kv_source(last_layer) &&
        !hparams.dsv41_is_index_source(last_layer) &&
        c1_reader(last_layer) && c1_reader(last_layer - 1) && hparams.dsv41_topk_source[last_layer] >= 0;
    if (request_layers) {
        const bool req_out_last = n_outputs == 1 && ubatch.output && ubatch.output[n_tokens - 1];
        const bool req_out_none = n_outputs == 0;
        if (!(req_out_last || req_out_none)) {
            request_layers = false;
        } else if (req_out_last && params.prefill_end_pos != (llama_pos) ubatch.pos[n_tokens - 1] + 1) {
            request_layers = false;
        }
        for (int64_t i = 0; request_layers && i < n_tokens; ++i) {
            const bool out_ok = req_out_last ? (bool(ubatch.output[i]) == (i == n_tokens - 1)) :
                (!ubatch.output || !ubatch.output[i]);
            if (ubatch.pos[i] != ubatch.pos[0] + i || ubatch.batch_idx[i] != ubatch.batch_idx[0] + i ||
                    ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != ubatch.seq_id[0][0] || !out_ok) {
                request_layers = false;
                break;
            }
        }
    }
    const auto * whole_mode = std::getenv("INFERSSD_P02_WHOLE_BATCH");
    const bool guarded_tail = request_layers && whole_mode && std::strcmp(whole_mode, "2") == 0;
    // 动态分组可能改变后续批宽。保护模式只裁最后一个分组，此前各组、回退图均保留全部行。
    if (guarded_tail && !params.prefill_last_micro) { request_layers = false; }
    const bool whole_tail = request_layers && whole_mode && (guarded_tail || std::strcmp(whole_mode, "1") == 0);
    std::array<uint32_t, LLAMA_MAX_LAYERS> req_comp_rows = {};
    std::array<uint32_t, LLAMA_MAX_LAYERS> req_raw_rows  = {};
    if (request_layers) {
        std::array<uint32_t, LLAMA_MAX_LAYERS> comp_w = {};
        std::array<uint32_t, LLAMA_MAX_LAYERS> raw_w  = {};
        const uint32_t left = (uint32_t)(hparams.n_swa > 0 ? hparams.n_swa - 1 : 0);
        const uint32_t micro = guarded_tail ? params.prefill_last_micro : 0;
        const auto span = [&](uint32_t width, uint32_t history) {
            return dsv41_tail::aligned_tail(width, history, micro, uint32_t(params.prefill_end_pos));
        };
        comp_w[last_layer] = span(2, 0);
        raw_w[last_layer]  = span(comp_w[last_layer], left);
        for (int l = last_layer - 1; l >= req_first; --l) {
            comp_w[l] = raw_w[l + 1];
            raw_w[l]  = span(comp_w[l], left);
        }
        const llama_pos p0      = ubatch.pos[0];
        const llama_pos pend    = p0 + n_tokens;
        const llama_pos req_end = params.prefill_end_pos;
        auto count_tail = [&](uint32_t width) -> uint32_t {
            const llama_pos start = req_end - (llama_pos) width;
            if (start >= pend) { return 0; }
            if (start <= p0)   { return (uint32_t) n_tokens; }
            return (uint32_t)(pend - start);
        };
        for (int l = req_first; l <= last_layer; ++l) {
            req_comp_rows[l] = count_tail(comp_w[l]);
            req_raw_rows[l]  = count_tail(raw_w[l]);
            if (whole_tail) {
                // 模式 1 只在本层取整，模式 2 还会把额外查询的历史依赖逐层向前传递。
                if (req_comp_rows[l]) { req_comp_rows[l] = uint32_t(n_tokens); }
                if (req_raw_rows[l])  { req_raw_rows[l]  = uint32_t(n_tokens); }
            }
        }
        for (int l = req_first + 1; l <= last_layer; ++l) {
            GGML_ASSERT(req_raw_rows[l] == req_comp_rows[l - 1]);
        }
        GGML_ASSERT(req_raw_rows[req_first] <= (uint32_t) n_tokens);
    }
    // 整批模式额外计算的前导查询可能跨过原来的裁剪边界。显式清零被跳过层的窗口尾，
    // 防止这些多算的行读到旧槽位。真实依赖的历史在跳层前另行发布，不在此范围内。
    const auto clear_omitted_windows = [&](int first) {
        if (!whole_tail || first > last_layer || hparams.n_swa <= 1) { return; }
        const int64_t n = std::min<int64_t>(n_tokens, hparams.n_swa - 1);
        auto * slots = inp_attn->get_k_idxs();
        GGML_ASSERT(slots->type == GGML_TYPE_I64 && slots->ne[0] == n_tokens);
        auto * tail = ggml_view_1d(ctx0, slots, n, (n_tokens - n) * slots->nb[0]);
        auto * zero = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hparams.n_embd_head_k(), 1, n), 0.0f);
        for (int l = first; l <= last_layer; ++l) {
            GGML_ASSERT(req_raw_rows[l] == 0 && req_comp_rows[l] == 0);
            ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, zero, tail, l));
        }
    };
    const bool multi_has_output = multi_layers && multi_out_last;
    const bool req_at_end = request_layers && params.prefill_end_pos == (llama_pos) ubatch.pos[n_tokens - 1] + 1;
    res->dsv41_raw_prefix_end = request_layers
        ? (req_at_end ? std::max<llama_pos>(0, ubatch.pos[n_tokens - 1] - 128) : 0)
        : (multi_layers ? std::max<llama_pos>(0, ubatch.pos[n_tokens - 1] - 128) : 0);
    ggml_tensor * inp_out_ids = (final_query_only || multi_layers || request_layers) ? nullptr : build_inp_out_ids();

    // Decide per index-source group whether every consumer supports direct I32 sparse indices.
    if (ggml_tensor * raw_idxs = inp_attn->get_kq_raw_idxs()) {
        const int64_t n_embd_head = hparams.n_embd_head_k();
        const int64_t n_raw       = inp_attn->mctx->get_n_kv();
        const int64_t n_raw_max   = raw_idxs->ne[0];

        for (int il = 0; il < n_layer; ++il) {
            const int64_t ratio = hparams.dsv4_compress_ratios[il];
            if (ratio == 0 || !hparams.dsv41_is_index_source(il)) {
                continue;
            }
            const bool use_csa = (uint32_t) ratio == inp_dsv4->mctx->get_csa_state()->get_ratio();
            const auto & inp_comp = use_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
            if (!inp_comp.kq_mask) {
                continue;
            }

            const int64_t n_comp   = inp_comp.kq_mask->ne[0];
            const int64_t n_stream = inp_comp.kq_mask->ne[3];
            const int64_t n_tps    = inp_comp.kq_mask->ne[1];
            const int64_t n_top_k  = std::min<int64_t>(n_comp, (int64_t) hparams.indexer_top_k);
            const int64_t n_idx    = n_top_k + n_raw_max;

            // Check that the source layer's device supports ggml_top_k_idx on the tiled shape.
            const int64_t n_probe_tps = n_stream == 1
                    ? dsv41_indexer_tile_tokens(n_comp, hparams.indexer_n_head, n_tps, /*fused=*/true)
                    : n_tps;
            bool ok = false;
            {
                alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
                ggml_init_params p = { sizeof(buf), buf, true };
                ggml_context * pctx = ggml_init(p);
                ggml_tensor * p_topk = ggml_new_tensor_4d(pctx, GGML_TYPE_I32, n_top_k, n_probe_tps, 1, n_stream);
                ggml_tensor * p_mask = ggml_new_tensor_4d(pctx, inp_comp.kq_mask->type, n_comp, n_probe_tps, 1, n_stream);
                ggml_tensor * p_raw  = ggml_new_tensor_4d(pctx, GGML_TYPE_I32, n_raw_max, n_probe_tps, 1, n_stream);
                ggml_tensor * p_op   = ggml_top_k_idx(pctx, p_topk, p_mask, nullptr, nullptr, p_raw, (int32_t) n_comp, (int32_t) n_raw);
                ok = ggml_backend_dev_supports_op(model.dev_layer(il), p_op);
                ggml_free(pctx);
            }

            // Check that the source and every reader layer support FA with GGML_FLASH_ATTN_MASK_SPARSE_IDX.
            for (int r = il; ok && r < n_layer; ++r) {
                if (r != il && hparams.dsv41_topk_source[r] != il) {
                    continue;
                }
                const ggml_type kv_type = inp_attn->mctx->get_k(ctx0, r)->type;
                ok = can_use_fa_sparse_idx(model.dev_layer(r),
                        n_embd_head, n_embd_head, n_tps, n_raw + n_comp,
                        n_head, 1, n_stream, n_idx, kv_type, kv_type,
                        model.layers[r].attn_sinks != nullptr);
            }
            sparse_idx_sources[il] = ok;
        }
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // Layer 0 has no previous sublayer to take a mix from, so the reference hands it a one-hot that
    // selects the first copy.
    ggml_tensor * pre_mix = ggml_concat(ctx0,
            ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1,      n_tokens), 1.0f),
            ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc - 1, n_tokens), 0.0f), 0);
    cb(pre_mix, "hc_pre_init", -1);

    const auto tail_columns = [&](ggml_tensor * t, uint32_t count) {
        const auto rows = static_cast<uint32_t>(t->ne[1]);
        GGML_ASSERT(count > 0 && count <= rows);
        auto * view = dsv41_tail::query_columns(ctx0, t, {0, rows}, {rows - count, rows});
        GGML_ASSERT(view != nullptr);
        return view;
    };
    const auto tail_planes = [&](ggml_tensor * t, uint32_t count) {
        GGML_ASSERT(count > 0 && count <= t->ne[2] && t->ne[3] == 1);
        return ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], count, t->nb[1], t->nb[2], (t->ne[2] - count)*t->nb[2]);
    };

    for (int il = 0; il < n_layer; ++il) {
        // the engram sits before the block and writes straight into the stream; embedding input has no token ids,
        // so it skips the Engram, like the reference's masked (image) positions
        if (model.engram_index(il) >= 0 && ubatch.token) {
            inpL = build_engram(inpL, build_inp_engram(il), il);
            cb(inpL, "engram_out", il);
        }

        if (cparams.embeddings_layer_inp[il]) {
            // Average the HC copies after Engram and before the attention pre-mix.
            // P02 request-level clipping narrows inpL below n_tokens; the tap keeps exactly
            // the tail rows that were computed so the draft can inject their original positions.
            const int64_t tap_rows = inpL->ne[2];
            GGML_ASSERT(tap_rows > 0 && tap_rows <= n_tokens);
            auto * copies = ggml_cont(ctx0, ggml_permute(ctx0, inpL, 1, 0, 2, 3));
            auto * tap = ggml_reshape_2d(ctx0, ggml_mean(ctx0, copies), n_embd, tap_rows);
            cb(tap, "dspark_target_layer_inp", il);
            res->t_layer_inp[il] = tap;
            ggml_build_forward_expand(gf, tap);
        }

        const bool req_layer = request_layers && il >= req_first;
        const uint32_t req_rw = req_layer ? req_raw_rows[il] : 0;
        const uint32_t req_qw = req_layer ? req_comp_rows[il] : 0;
        const bool trim38 = multi_layers && il == last_layer - 1;
        const bool trim39 = multi_layers && il == last_layer;
        if (trim38) {
            const uint32_t raw38_rows = std::min<uint32_t>(n_tokens, 2u*hparams.n_swa + 1u);
            inpL = tail_planes(inpL, raw38_rows);
            pre_mix = tail_columns(pre_mix, raw38_rows);
        }
        ggml_tensor * residual = inpL;
        ggml_tensor * attn_pre = nullptr;
        ggml_tensor * post     = nullptr;
        ggml_tensor * comb     = nullptr;

        // this sublayer's mixes are for the next one, so the collapse uses the incoming mix
        build_hc_mixes(inpL,
                model.layers[il].hc_attn_fn,
                model.layers[il].hc_attn_scale,
                model.layers[il].hc_attn_base,
                &attn_pre, &post, &comb, il);

        cur = build_hc_pre(inpL, pre_mix, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        const bool trim_final = !multi_layers && !request_layers && final_query_only && il == last_layer;
        const bool req_last = req_layer && il == last_layer && !whole_tail;
        const bool split_shared = trim39 || (trim_final && final_shared_pair) || req_last;
        if (req_layer) {
            ggml_tensor * norm_req = cur;
            if (il == req_first) {
                GGML_ASSERT((uint32_t) inpL->ne[2] == (uint32_t) n_tokens);
                const int64_t ratio_req = hparams.dsv4_compress_ratios[il];
                const bool use_csa_req = (uint32_t) ratio_req == inp_dsv4->mctx->get_csa_state()->get_ratio();
                const auto & inp_comp_req = use_csa_req ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
                if (hparams.dsv41_is_kv_source(il) && inp_comp_req.state_pos) {
                    publish_owned_history_v41(inp_dsv4, inp_comp_req, norm_req, use_csa_req, ratio_req, il);
                }
                if (req_qw == 0) {
                    if (req_rw > 0) {
                        build_raw_write_v41(inp_dsv4, tail_columns(norm_req, req_rw), inp_pos, il, n_tokens - req_rw);
                    }
                    clear_omitted_windows(il + int(req_rw > 0));
                    break;
                }
                GGML_ASSERT(req_rw >= req_qw && req_rw > 0);
                if (req_rw != (uint32_t) n_tokens) {
                    norm_req = tail_columns(norm_req, req_rw);
                }
            } else {
                GGML_ASSERT(req_rw > 0 && req_rw <= (uint32_t) n_tokens);
                GGML_ASSERT((uint32_t) inpL->ne[2] == req_rw);
                if (req_qw == 0) {
                    build_raw_write_v41(inp_dsv4, norm_req, inp_pos, il, n_tokens - req_rw);
                    clear_omitted_windows(il + 1);
                    break;
                }
                GGML_ASSERT(req_qw <= req_rw);
            }
            cur = build_attention_v41(inp_dsv4, norm_req, tail_columns(norm_req, req_qw), inp_pos, il,
                    n_tokens - req_rw, /*skip_owner_publish=*/true);
            residual = tail_planes(residual, req_qw);
            comb     = tail_planes(comb, req_qw);
            post     = tail_columns(post, req_qw);
            attn_pre = tail_columns(attn_pre, req_qw);
        } else if (trim38) {
            const uint32_t raw38_rows = std::min<uint32_t>(n_tokens, 2u*hparams.n_swa + 1u);
            const uint32_t q38_rows = std::min<uint32_t>(n_tokens, multi_rows);
            const uint32_t raw38_start = n_tokens - raw38_rows;
            cur = build_attention_v41(inp_dsv4, cur, tail_columns(cur, q38_rows), inp_pos, il, raw38_start);
            residual = tail_planes(residual, q38_rows);
            comb = tail_planes(comb, q38_rows);
            post = tail_columns(post, q38_rows);
            attn_pre = tail_columns(attn_pre, q38_rows);
        } else if (trim39) {
            const uint32_t raw39_rows = std::min<uint32_t>(n_tokens, multi_rows);
            const uint32_t raw39_start = n_tokens - raw39_rows;
            if (multi_has_output) {
                cur = build_attention_v41(inp_dsv4, cur, tail_columns(cur, 2), inp_pos, il, raw39_start);
                residual = tail_planes(residual, 2);
                comb = tail_planes(comb, 2);
                post = tail_columns(post, 2);
                attn_pre = tail_columns(attn_pre, 2);
            } else {
                build_raw_write_v41(inp_dsv4, cur, inp_pos, il, raw39_start);
                inpL = tail_planes(residual, 1);
                pre_mix = tail_columns(pre_mix, 1);
                continue;
            }
        } else if (trim_final) {
            const uint32_t query_rows = final_query_rows;
            const uint32_t ffn_rows = split_shared ? 2 : 1;
            cur = build_attention_v41(inp_dsv4, cur, tail_columns(cur, query_rows), inp_pos, il, 0);
            if (ffn_rows < query_rows) {
                cur = tail_columns(cur, ffn_rows);
            }
            residual = tail_planes(residual, ffn_rows);
            comb = tail_planes(comb, ffn_rows);
            post = tail_columns(post, ffn_rows);
            attn_pre = tail_columns(attn_pre, ffn_rows);
        } else {
            cur = build_attention_v41(inp_dsv4, cur, cur, inp_pos, il);
        }

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;

        // the FFN mix is what the next layer's attention collapses with
        build_hc_mixes(inpL,
                model.layers[il].hc_ffn_fn,
                model.layers[il].hc_ffn_scale,
                model.layers[il].hc_ffn_base,
                &pre_mix, &post, &comb, il);

        cur = build_hc_pre(inpL, attn_pre, il);
        cb(cur, "hc_ffn_pre", il);
        ggml_tensor * ffn_pre = cur;

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, post);
        ggml_build_forward_expand(gf, comb);

        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & layer = model.layers[il];
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;

        // an embedding batch (mtmd) routes with the vision bias when the file has one
        if (ubatch.embd != nullptr && layer.ffn_exp_probs_b_vl) {
            exp_probs_b = layer.ffn_exp_probs_b_vl;
        }

        if (il + 1 < n_layer) {
            const auto & next = model.layers[il + 1];
            ggml_tensor * hint = build_moe_prefetch_hint(ffn_pre, next.ffn_norm, next.ffn_gate_inp,
                next.ffn_exp_probs_b, (llama_expert_gating_func_type) hparams.expert_gating_func, n_expert, il);
            // lookahead_p02: under P02 request clipping layer il+1's MoE runs on its own tail rows
            // (req_comp_rows[il+1]), fewer than il's FFN rows; keep only those predicted rows.
            if (hint && request_layers && il + 1 >= req_first) {
                const uint32_t next_rows = req_comp_rows[il + 1];
                if (next_rows == 0 || next_rows > (uint32_t) hint->ne[1]) {
                    hint = nullptr; // next layer has no MoE rows in this ubatch (or unexpected width)
                } else if (next_rows != (uint32_t) hint->ne[1]) {
                    hint = tail_columns(hint, next_rows);
                }
            }
            cpu_sink_prefetch_hint = hint;
        }

        const auto gating_op = static_cast<llama_expert_gating_func_type>(hparams.expert_gating_func);
        ggml_tensor * routed_logits = nullptr;
        auto * routed_in = split_shared ? tail_columns(cur, 1) : cur;
        if (split_shared && model.n_gpu_layers() == 0 && layer.ffn_gate_inp->type == GGML_TYPE_F32) {
            const bool fp32_logits = gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32;
            auto * logits_pair = build_lora_mm(layer.ffn_gate_inp, cur, nullptr,
                    fp32_logits ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
            cb(logits_pair, "ffn_moe_logits", il);
            routed_logits = tail_columns(logits_pair, 1);
        }
        ggml_tensor * moe_out = build_moe_ffn(routed_in,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                gating_op,
                il, routed_logits);
        cb(moe_out, "ffn_moe_out", il);
        cpu_sink_prefetch_hint = nullptr;

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);
        if (split_shared) {
            ffn_shexp = tail_columns(ffn_shexp, 1);
            residual = tail_planes(residual, 1);
            comb = tail_planes(comb, 1);
            post = tail_columns(post, 1);
            pre_mix = tail_columns(pre_mix, 1);
        }

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_last", il);
    }

    if (request_layers && inpL->ne[2] != 1) {
        inpL    = tail_planes(inpL, 1);
        pre_mix = tail_columns(pre_mix, 1);
    }
    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        inpL = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, flat, inp_out_ids), n_embd, hc, n_outputs);
        pre_mix = ggml_get_rows(ctx0, pre_mix, inp_out_ids);
    }

    // The last layer's FFN mix is the one nothing has consumed, and it collapses the copies here.
    cur = build_hc_pre(inpL, pre_mix, -1);
    cb(cur, "hc_out", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
