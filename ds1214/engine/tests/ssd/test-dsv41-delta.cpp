#include "llama-batch.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void verify(int first_pos, int drafts, bool disabled, bool grow = false) {
    llama_model model(llama_model_default_params());
    model.arch = LLM_ARCH_DEEPSEEK41;
    auto & hp = model.hparams;
    hp.n_layer = 3;
    hp.n_ctx_train = grow ? 32768 : 1024;
    hp.n_embd = 4;
    hp.n_head_arr.fill(1);
    hp.n_head_kv_arr.fill(1);
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 4;
    hp.n_embd_head_k_swa = hp.n_embd_head_v_swa = 4;
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hp.n_swa = 4;
    hp.swa_layers.fill(1);
    hp.indexer_head_size = 4;
    hp.dsv41_kv_source.fill(-1);
    hp.dsv41_index_key_source.fill(-1);
    for (int i = 0; i < 3; ++i) {
        hp.dsv41_kv_source[i] = i;
        hp.dsv4_compress_ratios[i] = i == 2 ? 8 : 2;
    }
    hp.dsv41_index_key_source[0] = 0;

    llama_kv_cache_dsv4 kv(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, false, false,
                          hp.n_ctx_train, 1, drafts + 1, 1, nullptr, nullptr);
    llama_vocab vocab;
    auto apply = [&](llama_pos first, llama_pos last) {
        const int n = last - first + 1;
        std::vector<float> embd(n * hp.n_embd);
        std::vector<llama_pos> pos(n);
        std::vector<int32_t> n_seq_id(n, 1);
        llama_seq_id seq0 = 0;
        std::vector<llama_seq_id *> seq_id(n, &seq0);
        std::vector<int8_t> output(n, 1);
        for (int i = 0; i < n; ++i) {
            pos[i] = first + i;
        }
        const llama_batch batch = { n, nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_id.data(), output.data() };
        llama_batch_allocr balloc(1);
        require(balloc.init(batch, vocab, &kv, hp.n_embd, 1, true), "batch rejected");
        auto mctx = kv.init_batch(balloc, drafts + 1, true);
        require(mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS && mctx->apply(), "batch not applied");
        return mctx;
    };
    apply(0, first_pos - 1);
    {
        auto reserve = kv.init_reserve(1024);
        const auto * memory = static_cast<const llama_kv_cache_dsv4_context *>(reserve.get());
        llama_batch_allocr test(1);
        const auto ub = test.ubatch_reserve(drafts + 1, 1);
        require(memory->get_csa_plan(ub).delta_src_idxs.size() == size_t(disabled ? 0 : drafts / 2),
                "sizing plan must account for verifier snapshot rows");
        require(memory->get_lid_plan(ub).delta_src_idxs.empty(), "sizing must not add indexer snapshots");
    }
    if (disabled) {
        require(!kv.get_csa_state()->has_delta_snapshot(), "disabled mode must not allocate snapshot tensors");
        require(!kv.begin_verified_batch(0, 2, 7), "disabled mode must not arm");
        apply(2, 7);
        require(kv.verified_prefix_error(0, 2, 5, 7) != nullptr, "disabled mode cannot repair an overwritten row");
        return;
    }
    const int last_pos = first_pos + drafts;
    const int kept = ((last_pos - 2) & ~1) + 1;
    require(!kv.begin_verified_batch(0, first_pos, first_pos + 32), "oversize verification must not arm");
    require(kv.begin_verified_batch(0, first_pos, last_pos), "snapshot not armed");
    if (grow) {
        const auto gen = kv.get_generation();
        require(kv.reserve_cells(drafts + 1), "cannot reserve compressed KV");
        std::printf("pre-plan KV generation %u -> %u, growable=%d\n", gen, kv.get_generation(), int(kv.get_can_grow()));
        require(!kv.get_can_grow() || kv.get_generation() != gen, "pre-plan growth fixture did not grow");
    }
    const auto mctx = apply(first_pos, last_pos);
    const auto * dsv4 = static_cast<const llama_kv_cache_dsv4_context *>(mctx.get());
    const auto & rows = dsv4->get_csa_plan().delta_src_idxs;
    std::vector<int32_t> expected;
    for (int pos = first_pos; pos <= last_pos - 2; ++pos) {
        if (pos % 2 == 0) { expected.push_back(pos - first_pos); }
    }
    require(rows == expected && rows.size() == size_t(drafts / 2), "incorrect snapshot source rows");
    require(dsv4->get_lid_plan().delta_src_idxs.empty(), "V4.1 LID must not take snapshots");
    require(kv.verified_prefix_error(0, first_pos, kept + 1, last_pos) == nullptr, "control: even cut should preflight");
    require(kv.verified_prefix_error(0, first_pos, kept, last_pos) != nullptr, "pending snapshot must not preflight");

    ggml_context_ptr ctx(ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true}));
    auto * gf = ggml_new_graph_custom(ctx.get(), 64, false);
    auto * idxs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, rows.size());
    const auto * state = kv.get_csa_state();
    ggml_tensor * projection[2][2];
    ggml_tensor * ring[2][2];
    const std::array<uint32_t, 4> bits = { 0x80000000, 0x7fa12345, 0x3f800001, 0x00000001 };
    for (int il = 0; il < 2; ++il) {
        for (auto & t : projection[il]) {
            t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, drafts + 1);
        }
        ring[il][0] = state->get_kv_all(ctx.get(), il)->view_src;
        ring[il][1] = state->get_score_all(ctx.get(), il)->view_src;
        require(state->build_delta_snapshot(ctx.get(), gf, projection[il][0], projection[il][1], idxs, il),
                "ratio-2 owner's copy nodes missing");
    }
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()));
    ggml_backend_tensor_set(idxs, rows.data(), 0, rows.size()*sizeof(int32_t));
    auto values = [&](int il, int kind, int row) {
        auto v = bits;
        v[2] += 100*il + 10*kind + row;
        return v;
    };
    for (int il = 0; il < 2; ++il) {
        for (int kind = 0; kind < 2; ++kind) {
            for (int row = 0; row <= drafts; ++row) {
                const auto v = values(il, kind, row);
                ggml_backend_tensor_set(projection[il][kind], v.data(), row*sizeof(v), sizeof(v));
            }
            const auto rejected = values(il, kind, kept + 1 - first_pos);
            ggml_backend_tensor_set(ring[il][kind], rejected.data(), 0, sizeof(rejected));
        }
    }
    require(ggml_backend_graph_compute(cpu.get(), gf) == GGML_STATUS_SUCCESS, "snapshot graph failed");
    kv.record_delta_graph(2);
    kv.finish_verified_batch(true);
    require(kv.verified_prefix_error(0, first_pos + 1, kept, last_pos) != nullptr, "snapshot must match verifier begin");
    require(kv.verified_prefix_error(0, first_pos, kept, last_pos) == nullptr, "odd cut should recover the accepted even projection");
    require(kv.commit_verified_prefix(0, first_pos, kept, last_pos), "odd cut failed to commit");
    require(kv.seq_pos_max(0) == kept - 1, "raw suffix survived commit");
    for (int il = 0; il < 2; ++il) {
        for (int kind = 0; kind < 2; ++kind) {
            std::array<uint32_t, 4> actual;
            ggml_backend_tensor_get(ring[il][kind], actual.data(), 0, sizeof(actual));
            require(actual == values(il, kind, kept - 1 - first_pos), "restore must preserve exact FP32 bits");
        }
    }
    if (grow) {
        if (kv.get_can_grow()) {
            require(kv.begin_verified_batch(0, kept, kept + 5), "stale-generation setup");
            apply(kept, kept + 5);
            kv.record_delta_graph(2);
            kv.finish_verified_batch(true);
            // 位置 7 会越过夹具中的 ratio-8 环，必须拒绝；位置 9 仅需恢复 ratio-2 的一行。
            const auto * other = kv.verified_prefix_error(0, kept, kept + 2, kept + 5);
            require(other && !std::strcmp(other, "target compressor ring overwrite"), "ratio-8 guard lost");
            require(!kv.verified_prefix_error(0, kept, kept + 4, kept + 5), "fixture missing live snapshot");
            const auto gen = kv.get_generation();
            require(kv.reserve_cells(8192) && kv.get_generation() != gen, "post-graph fixture did not grow");
            const auto * stale = kv.verified_prefix_error(0, kept, kept + 4, kept + 5);
            require(stale && !std::strcmp(stale, "target ratio-2 snapshot missing or stale"),
                    "post-graph growth must still invalidate a published snapshot");
        }
        return;
    }
    if (first_pos != 2) { return; }
    kv.clear(false);
    apply(0, 1);
    require(kv.begin_verified_batch(0, 2, 7), "second snapshot not armed");
    apply(2, 7);
    kv.record_delta_graph(1);
    kv.finish_verified_batch(true);
    require(kv.verified_prefix_error(0, 2, 5, 7) != nullptr, "incomplete owner coverage must not preflight");
}

int main(int argc, char ** argv) {
    const bool disabled = argc == 2 && std::strcmp(argv[1], "--disabled") == 0;
    verify(2, 5, disabled);
    if (!disabled) {
        verify(2, 5, false, true);
        verify(4, 31, false);
        verify(5, 31, false);
    }
}
