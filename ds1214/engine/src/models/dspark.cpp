#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <cmath>

void llm_build_dflash::build_dspark_dsv41(const llama_model & model) {
    auto * inp_pos = build_inp_pos();
    auto * attn = build_attn_inp_kv_iswa();
    const auto * cache = attn->mctx->get_swa();
    const int64_t head_dim = hparams.n_embd_head_k();
    const int64_t hc = hparams.dsv4_hc_mult;
    const auto rope = [&](ggml_tensor * x) {
        x = ggml_rope_ext(ctx0, x, inp_pos, nullptr, n_rot, rope_type, 0,
                freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(x, head_dim - n_rot);
    };
    const auto store_k = [&](ggml_tensor * kv, int il) {
        if (auto * rot = cache->get_k_rot(il)) {
            kv = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, rot, ggml_reshape_2d(ctx0, kv, head_dim, n_tokens)),
                    head_dim, 1, n_tokens);
        }
        ggml_build_forward_expand(gf, cache->cpy_k(ctx0, kv, attn->get_k_idxs_swa(), il));
    };
    const auto project_k = [&](const llama_layer & layer, ggml_tensor * x, int il) {
        auto * kv = build_lora_mm(layer.wkv, x);
        kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
        return rope(ggml_reshape_3d(ctx0, kv, head_dim, 1, n_tokens));
    };

    if (ubatch.embd && !ubatch.token) {
        const int64_t width = hparams.n_embd_inp_enc();
        auto features = std::make_unique<llm_graph_input_embd>(width);
        features->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(features->embd);
        auto * x = build_norm(build_lora_mm(model.fc, features->embd),
                model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        res->add_input(std::move(features));
        for (int il = 0; il < n_layer; ++il) {
            store_k(project_k(model.layers[il], x, il), il);
        }
        return;
    }

    const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    auto * embedding = model.tok_embd ? model.tok_embd : target->tok_embd;
    auto * output = model.output ? model.output : target->output;
    auto tokens = std::make_unique<llm_graph_input_embd>(n_embd);
    tokens->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens->tokens);
    auto * ids = tokens->tokens;
    res->t_inp_tokens = ids;
    auto * x = model.dspark_mask_embd ? build_dspark_input(model, ids, embedding) : ggml_get_rows(ctx0, embedding, ids);
    res->add_input(std::move(tokens));
    x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);

    ggml_tensor * pre = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        ggml_tensor * attn_pre, * post, * comb;
        build_hc_mixes(x, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &attn_pre, &post, &comb, il);
        auto * cur = pre ? build_hc_pre(x, pre, il) : ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, n_tokens, x->nb[2], 0));
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

        auto * qr = build_norm(build_lora_mm(layer.wq_a, cur), layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        auto * q = rope(ggml_reshape_3d(ctx0, build_lora_mm(layer.wq_b, qr), head_dim, n_head, n_tokens));
        ggml_build_forward_expand(gf, q);
        store_k(project_k(layer, cur, il), il);
        auto * k = cache->get_k(ctx0, il);
        auto * v = k;
        if (auto * rot = cache->get_k_rot(il)) {
            q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, rot, ggml_reshape_2d(ctx0, q, head_dim, n_head*n_tokens)),
                    head_dim, n_head, n_tokens);
        }
        auto * out = build_attn_mha(q, k, v, nullptr, attn->get_kq_mask_swa(), layer.attn_sinks,
                nullptr, 1.0f/std::sqrt(float(head_dim)), il);
        if (auto * rot = cache->get_k_rot(il)) {
            out = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, rot, ggml_reshape_2d(ctx0, out, head_dim, n_head*n_tokens)),
                    head_dim*n_head, n_tokens);
        }
        x = build_hc_post(build_attention_tail(out, inp_pos, n_tokens, il), x, post, comb, il);

        build_hc_mixes(x, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &pre, &post, &comb, il);
        cur = build_norm(build_hc_pre(x, attn_pre, il), layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * routed = build_moe_ffn(cur, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                layer.ffn_exp_probs_b, n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale, (llama_expert_gating_func_type) hparams.expert_gating_func, il);
        auto * shared = build_ffn(cur, layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr, layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        x = build_hc_post(ggml_add(ctx0, routed, shared), x, post, comb, il);
        ggml_build_forward_expand(gf, x);
    }

    auto * hidden = draft_output_rows(build_hc_pre(x, pre, -1));
    auto * norm = build_norm(hidden, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    auto * logits = build_lora_mm(output, norm);
    build_dspark_output(model, ids, hidden, logits, hidden);
}
