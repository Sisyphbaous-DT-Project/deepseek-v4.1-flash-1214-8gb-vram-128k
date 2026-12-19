// V4.1 单序列跨微批实验。外层保留原请求的输出映射，内层各有一份 KV 写入与注意力计划。
// 只在正式提交前允许撤销元数据并退回原路径，提交后的失败交由 decode 原有恢复逻辑处理。
namespace {
struct dsv41_pair_config {
    bool active = false;
    bool shared = false;
    bool native = false;
    bool partial = false;
    uint32_t rows = 512;
    int first = 0;
    int last = LLAMA_MAX_LAYERS - 1;

    int pieces(uint32_t total) const {
        return active ? dsv41_tail::microbatch_count(total, rows, partial && !native) : 0;
    }
};

static dsv41_pair_config dsv41_pair_settings() {
    dsv41_pair_config cfg;
    const char * mode = std::getenv("INFERSSD_PAIRED_PREFILL");
    if (!mode) { return cfg; }
    cfg.shared = std::strcmp(mode, "shared") == 0;
    cfg.native = std::strcmp(mode, "native") == 0;
    const auto * partial = std::getenv("INFERSSD_PAIR_PARTIAL");
    cfg.partial = partial && std::strcmp(partial, "1") == 0;
    if (!cfg.native && !cfg.shared && std::strcmp(mode, "serial") != 0) { return cfg; }
    if (const auto * value = std::getenv("INFERSSD_PAIR_ROWS"))  { cfg.rows  = uint32_t(std::atoi(value)); }
    if (const auto * value = std::getenv("INFERSSD_PAIR_FIRST")) { cfg.first = std::atoi(value); }
    if (const auto * value = std::getenv("INFERSSD_PAIR_LAST"))  { cfg.last  = std::atoi(value); }
    cfg.active = cfg.rows > 1 && cfg.rows <= UINT32_MAX / 8 && cfg.first >= 0 && cfg.last >= cfg.first;
    return cfg;
}

// 各份原始图只记录节点顺序。按相同物理层交错展开，保留独立展开的 KV、压缩器状态等写操作。
struct dsv41_pair_cursor {
    llm_graph_result & graph;
    int at = 0;
    size_t sink = 0;

    bool until(ggml_cgraph * out, ggml_tensor * stop) {
        auto * gf = graph.get_gf();
        while (at < ggml_graph_n_nodes(gf)) {
            auto * node = ggml_graph_node(gf, at);
            if (node == stop) { return true; }
            ggml_build_forward_expand(out, node);
            ++at;
        }
        return stop == nullptr;
    }
};

static bool dsv41_pair_args(const llama_ssd_cpu_sink_node & a, const llama_ssd_cpu_sink_node & b) {
    if (!a.prefill || !b.prefill || a.runtime != b.runtime || a.slots != 6 || b.slots != a.slots ||
            a.activation.kind != b.activation.kind || a.layer != b.layer ||
            a.post_exp_norm || b.post_exp_norm || a.up_bias || b.up_bias || a.gate_bias || b.gate_bias ||
            a.down_bias || b.down_bias || !a.output || !b.output || a.output->ne[0] != b.output->ne[0]) {
        return false;
    }
    for (auto * op : {a.output, b.output}) {
        if (op->op != GGML_OP_CUSTOM || op->type != GGML_TYPE_F32 || op->view_src || op->data ||
                !ggml_is_contiguous(op) || op->ne[1] < 1 || op->ne[2] != 1 || op->ne[3] != 1) {
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            auto * x = op->src[i];
            if (!x || x->type != (i == 1 ? GGML_TYPE_I32 : GGML_TYPE_F32) || !ggml_is_contiguous(x) ||
                    ggml_nelements(x) != (i == 0 ? op->ne[0] : a.slots) * op->ne[1]) {
                return false;
            }
        }
        for (int i = 3; i < GGML_MAX_SRC; ++i) {
            if (i != 4 && op->src[i]) { return false; }
        }
        if (auto * hint = op->src[4]; hint && (hint->type != GGML_TYPE_I32 || !ggml_is_contiguous(hint))) {
            return false;
        }
    }
    auto * ha = a.output->src[4];
    auto * hb = b.output->src[4];
    return !ha || !hb || ha->ne[0] == hb->ne[0];
}

// 每个线程只写目标矩阵里自己的一段完整行。输入和输出无别名，末段允许非整批。
static void dsv41_copy_columns(ggml_tensor * dst, int ith, int nth, void *) {
    const auto first = dst->ne[1] * ith / nth;
    const auto last  = dst->ne[1] * (ith + 1) / nth;
    const size_t stride = dst->nb[1];
    int64_t offset = 0;
    for (auto * src : dst->src) {
        if (!src || offset >= last) { break; }
        const auto begin = std::max(first, offset);
        const auto end   = std::min(last, offset + src->ne[1]);
        if (begin < end) {
            std::memcpy(static_cast<char *>(dst->data) + begin * stride,
                        static_cast<const char *>(src->data) + (begin - offset) * stride,
                        (end - begin) * stride);
        }
        offset += src->ne[1];
    }
}

// 按原始列顺序做平衡拼接，避免每多一批就重新复制整个前缀。
static ggml_tensor * dsv41_join_columns(ggml_context * ctx, std::vector<ggml_tensor *> parts,
                                          ggml_backend_sched_t sched, ggml_backend_t cpu) {
    if (parts.empty()) { return nullptr; }
    while (parts.size() > 1) {
        size_t write = 0;
        for (size_t i = 0; i < parts.size(); i += 2) {
            auto * combined = parts[i];
            if (i + 1 != parts.size()) {
                combined = ggml_concat(ctx, combined, parts[i + 1], 1);
                if (cpu) { ggml_backend_sched_set_tensor_backend(sched, combined, cpu); }
            }
            parts[write++] = combined;
        }
        parts.resize(write);
    }
    return parts.front();
}

static void dsv41_pair_join(llm_graph_result & out, const std::vector<llama_ssd_cpu_sink_node *> & group,
                             ggml_backend_sched_t sched, ggml_backend_t cpu) {
    auto * ctx = out.get_ctx();
    auto * first = group.front();
    const auto width = first->output->ne[0];
    std::vector<ggml_tensor *> inputs[5];
    int64_t total = 0;
    for (auto * node : group) {
        auto * op = node->output;
        total += op->ne[1];
        for (int j = 0; j < 3; ++j) {
            inputs[j].push_back(ggml_reshape_2d(ctx, op->src[j], j ? first->slots : width, op->ne[1]));
        }
        if (op->src[4]) { inputs[4].push_back(op->src[4]); }
    }
    ggml_tensor * args[5] = {};
    static const bool pack_input = [] {
        const auto * value = std::getenv("INFERSSD_PAIR_PACK");
        return value && std::strcmp(value, "1") == 0;
    }();
    // 仅合并已验证的连续浮点激活。小型 ID、权重和可选提示沿用原图。
    if (pack_input && cpu && inputs[0].size() > 2 && inputs[0].size() < GGML_MAX_SRC) {
        args[0] = ggml_custom_4d(ctx, GGML_TYPE_F32, width, total, 1, 1,
                inputs[0].data(), int(inputs[0].size()), dsv41_copy_columns, GGML_N_TASKS_MAX, nullptr);
        ggml_format_name(args[0], "ffn_pair_input-%d", first->layer);
        ggml_backend_sched_set_tensor_backend(sched, args[0], cpu);
    }
    for (int j = args[0] ? 1 : 0; j < 5; ++j) {
        args[j] = dsv41_join_columns(ctx, std::move(inputs[j]), sched, cpu);
    }
    auto * joint = ggml_custom_4d(ctx, GGML_TYPE_F32, width, total, 1, 1,
            args, args[4] ? 5 : 3, llama_ssd_cpu_sink_compute, GGML_N_TASKS_MAX, first);
    ggml_format_name(joint, "ffn_moe_pair-%d", first->layer);
    ggml_backend_sched_set_tensor_backend(sched, joint, cpu);
    // 原节点在排图前变为连续复制，后续已有的 view 仍取自身微批的独立存储。
    size_t offset = 0;
    for (auto * node : group) {
        auto * op = node->output;
        auto * part = ggml_view_2d(ctx, joint, width, op->ne[1], joint->nb[1], offset);
        offset += ggml_nbytes(op);
        op->op = GGML_OP_CONT;
        std::fill_n(op->src, GGML_MAX_SRC, nullptr);
        op->src[0] = part;
        std::memset(op->op_params, 0, sizeof(op->op_params));
    }
}

static int dsv41_pair_schedule(llm_graph_result & out, const dsv41_pair_config & cfg,
                               ggml_backend_sched_t sched, ggml_backend_t cpu) {
    auto * gf = out.get_gf();
    std::vector<dsv41_pair_cursor> cursors;
    for (auto & child : out.pair_children) { cursors.push_back({*child}); }
    int count = 0;
    for (;;) {
        int next = LLAMA_MAX_LAYERS;
        for (const auto & c : cursors) {
            if (c.sink < c.graph.cpu_sink_nodes.size()) {
                const int layer = c.graph.cpu_sink_nodes[c.sink]->layer;
                if (layer < 0 || layer >= LLAMA_MAX_LAYERS) { return 0; }
                next = std::min(next, layer);
            }
        }
        if (next == LLAMA_MAX_LAYERS) { break; }
        std::vector<llama_ssd_cpu_sink_node *> group;
        std::string sizes;
        for (auto & c : cursors) {
            if (c.sink == c.graph.cpu_sink_nodes.size()) {
                // 已裁完专家的早期批仍可能有最后一层 raw 写入，必须先于后续批展开。
                if (!c.until(gf, nullptr)) { return 0; }
                continue;
            }
            auto * node = c.graph.cpu_sink_nodes[c.sink].get();
            if (node->layer != next) { continue; }
            if (!c.until(gf, node->output)) { return 0; }
            if (!group.empty() && !dsv41_pair_args(*group.back(), *node)) { return 0; }
            group.push_back(node);
            if (!sizes.empty()) { sizes += ","; }
            sizes += std::to_string(node->output->ne[1]);
            ++c.at;
            ++c.sink;
        }
        if (group.size() > 1 && next >= cfg.first && next <= cfg.last) {
            LLAMA_LOG_INFO("[ssd_pair_layer] mode=%s layer=%d pieces=%zu rows=%s ranks=%d\n",
                    cfg.shared ? "shared" : "serial", next, group.size(), sizes.c_str(), group.front()->slots);
            if (cfg.shared) { dsv41_pair_join(out, group, sched, cpu); }
            ++count;
        }
        for (auto * node : group) { ggml_build_forward_expand(gf, node->output); }
    }
    if (!count) { return 0; }
    for (auto & c : cursors) {
        if (!c.until(gf, nullptr)) { return 0; }
        out.dsv41_raw_prefix_end = std::max(out.dsv41_raw_prefix_end, c.graph.dsv41_raw_prefix_end);
    }
    auto & final = cursors.back().graph;
    out.t_logits = final.t_logits;
    out.t_argmax = final.t_argmax;
    out.t_embd = final.t_embd;
    // DSpark 接收各层实际保留的连续尾部，原批位置由 extract_layer_inputs 统一映射。
    for (size_t il = 0; il < out.t_layer_inp.size(); ++il) {
        std::vector<ggml_tensor *> taps;
        for (auto & c : cursors) {
            auto * tap = c.graph.t_layer_inp[il];
            if (!taps.empty() && (!tap || tap->ne[1] != cfg.rows)) { return 0; }
            if (tap) { taps.push_back(tap); }
        }
        if (taps.empty()) { continue; }
        auto * all = dsv41_join_columns(out.get_ctx(), std::move(taps), sched, nullptr);
        ggml_set_output(all);
        ggml_build_forward_expand(gf, all);
        out.t_layer_inp[il] = all;
        LLAMA_LOG_INFO("[ssd_pair_tap] layer=%zu rows=%" PRId64 "\n", il, all->ne[1]);
    }
    for (auto & child : out.pair_children) {
        for (auto & desc : child->cpu_sink_nodes) {
            out.cpu_sink_nodes.emplace_back(std::move(desc));
        }
        child->cpu_sink_nodes.clear();
    }
    return count;
}
} // namespace

bool llama_context::process_dsv41_pair(const llama_ubatch & ub, llm_graph_type gtype,
        llama_memory_context_i * outer, ggml_status & ret) {
    static const dsv41_pair_config cfg = dsv41_pair_settings();
    const int count = cfg.pieces(ub.n_tokens);
    if (!count || cfg.native || model.arch != LLM_ARCH_DEEPSEEK41 || gtype != LLM_GRAPH_TYPE_DECODER ||
            !outer || !memory || !cpu_sink_runtime || cpu_sink_decode_active || !graph_reuse_disable ||
            cparams.n_seq_max != 1 || cparams.pipeline_parallel || !cparams.causal_attn || cparams.warmup ||
            cparams.embeddings || cparams.embeddings_nextn || !sampling.samplers.empty() || kv_spilled_layers ||
            ub.n_pos != 1 || ub.n_seqs_unq != 1 || !ub.token || ub.embd ||
            !ub.pos || !ub.seq_id || !ub.n_seq_id || !ub.output || !ub.batch_idx ||
            n_outputs > 1 || ub.pos[0] < 0 || ub.pos[0] - 1 != memory->seq_pos_max(0)) {
        return false;
    }
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (ub.pos[i] != ub.pos[0] + llama_pos(i) || ub.batch_idx[i] != ub.batch_idx[0] + int32_t(i) ||
                ub.n_seq_id[i] != 1 || ub.seq_id[i][0] != 0 || bool(ub.output[i]) != (n_outputs == 1 && i + 1 == ub.n_tokens)) {
            return false;
        }
    }

    // 每一批独立保留预提交撤销信息，按逆序撤销，绑定掩码时再依次应用。
    std::vector<llama_memory_context_ptr> parts(count);
    std::vector<std::unique_ptr<llama_batch_allocr>> split(count);
    struct output_guard {
        uint32_t & ref;
        uint32_t original;
        ~output_guard() { ref = original; }
    } outputs{n_outputs, n_outputs};
    auto & out = *gf_res_prev;
    ggml_backend_sched_synchronize(sched.get());
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    ggml_backend_sched_ssd_set_dense_decode(sched.get(), !dense_gpu_phase_gate_enabled);
    clear_gf_cache();
    out.reset();
    gf_res_prev_n_tokens = 0;
    const uint64_t generation = expert_homes_generation();
    const auto restore = [&]() {
        ggml_backend_sched_synchronize(sched.get());
        bool restored = true;
        for (int i = count - 1; i >= 0; --i) {
            if (parts[i] && !parts[i]->cancel_precompute()) { restored = false; }
        }
        ggml_backend_sched_reset(sched.get());
        out.reset();
        if (!restored) {
            memory->clear(true);
            LLAMA_LOG_ERROR("[ssd_pair] event=undo_failed\n");
        }
        return restored;
    };
    const auto decline = [&](const char * reason) {
        LLAMA_LOG_WARN("[ssd_pair] event=decline reason=%s rows=%u\n", reason, ub.n_tokens);
        if (!restore()) { ret = GGML_STATUS_FAILED; return true; }
        return false;
    };
    try {
        for (int i = 0; i < count; ++i) {
            split[i] = std::make_unique<llama_batch_allocr>(1);
            const auto range = dsv41_tail::microbatch(ub.n_tokens, cfg.rows, count, i);
            const uint32_t offset = range.begin;
            const uint32_t rows = range.end - range.begin;
            const llama_batch batch = { int32_t(rows), ub.token + offset, nullptr, ub.pos + offset,
                ub.n_seq_id + offset, ub.seq_id + offset, ub.output + offset };
            if (!split[i]->init(batch, model.vocab, memory.get(), model.hparams.n_embd, 1, false)) {
                return decline("split");
            }
            parts[i] = memory->init_batch(*split[i], rows, false);
            if (!parts[i] || parts[i]->get_status() != LLAMA_MEMORY_STATUS_SUCCESS ||
                    parts[i]->get_ubatch().n_tokens != rows || !parts[i]->apply_precompute()) {
                return decline("prepare");
            }
            const auto & part = parts[i]->get_ubatch();
            for (uint32_t j = 0; j < rows; ++j) {
                part.batch_idx[j] = ub.batch_idx[offset + j];
            }
            n_outputs = split[i]->get_n_outputs();
            if (n_outputs != (i == count - 1 ? outputs.original : 0)) { return decline("outputs"); }
            auto & child = out.pair_children.emplace_back(std::make_unique<llm_graph_result>(graph_max_nodes(cfg.rows)));
            auto params = graph_params(child.get(), part, parts[i].get(), gtype);
            if (params.prefill_end_pos > 0 && ub.pos[ub.n_tokens - 1] == params.prefill_end_pos - 1) {
                params.prefill_last_micro = cfg.rows;
            }
            if (!model.build_graph(params) || child->n_spilled_fa || child->n_ssd_stream_fa || child->n_pinned_fa ||
                    child->n_pinned_cpu_fa || child->dsv4_delta_owners) {
                return decline("graph");
            }
        }
        for (int i = count - 1; i > 0; --i) {
            if (!parts[i]->cancel_precompute()) { return decline("rewind"); }
        }
        auto * gf = out.get_gf();
        const int paired = dsv41_pair_schedule(out, cfg, sched.get(), backend_cpu);
        if (!paired || (n_outputs && !out.t_logits)) { return decline("join"); }
        if (expert_homes_generation() != generation) { return decline("placement"); }
        const auto populate = [&]() {
            auto & first = *out.pair_children[0];
            first.prefetch_inputs(&parts[0]->get_ubatch());
        };
        if (!reserve_compute_graph(gf, true, populate, cpu_prefill_reserve_pending ? ub.n_tokens : 0, &out) ||
                !ggml_backend_sched_alloc_prepared(sched.get(), gf)) {
            if (cpu_prefill_reserve_pending) {
                cpu_sink_runtime->release_workspace();
                cpu_sink_runtime->release_pass();
            }
            const bool failed_restore = decline("memory");
            if (!failed_restore && cfg.shared && cpu_prefill_reserve_pending && prefill_batch_prefix) {
                const auto * retry = std::getenv("INFERSSD_PAIR_REFIT");
                if (retry && std::strcmp(retry, "1") == 0) {
                    cpu_prefill_refit.join_refused(ub.n_tokens, cfg.rows);
                }
            }
            return failed_restore;
        }
        if (expert_homes_generation() != generation) { return decline("placement_after_reserve"); }
        cpu_prefill_used_sink = true;
        cpu_prefill_buffer_ubatch = std::max(cpu_prefill_buffer_ubatch, ub.n_tokens);
        if (cpu_prefill_reserve_pending) {
            cpu_prefill_reserve_pending = false;
            cpu_prefill_refit.admitted();
            if (!cpu_sink_runtime->phase_complete(false)) {
                ret = GGML_STATUS_FAILED;
                restore();
                return true;
            }
        }
        out.pair_children[0]->set_inputs(&parts[0]->get_ubatch());
        for (int i = 1; i < count; ++i) {
            if (!parts[i]->apply_precompute()) { return decline("apply_next"); }
            auto & next = *out.pair_children[i];
            next.prefetch_inputs(&parts[i]->get_ubatch());
            next.set_inputs(&parts[i]->get_ubatch());
        }
        LLAMA_LOG_INFO("[ssd_pair] event=submit mode=%s rows=%u micro=%u paired=%d nodes=%d start=%d pieces=%d\n",
                cfg.shared ? "shared" : "serial", ub.n_tokens, cfg.rows, paired, ggml_graph_n_nodes(gf), ub.pos[0], count);
        ret = graph_compute(gf, true, outer);
        ggml_backend_sched_synchronize(sched.get());
        if (outer->precompute_submitted()) {
            for (auto & part : parts) { part->submit_precompute(); }
        } else {
            restore();
            ret = GGML_STATUS_FAILED;
        }
        if (ret != GGML_STATUS_SUCCESS) { discard_failed_graph(); }
        LLAMA_LOG_INFO("[ssd_pair] event=finish status=%d rows=%u\n", int(ret), ub.n_tokens);
        return true;
    } catch (...) {
        if (!outer->precompute_submitted()) { restore(); }
        throw;
    }
}
