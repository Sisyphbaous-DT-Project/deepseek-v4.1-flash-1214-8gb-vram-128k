#include "models/dsv41-tail-plan.h"
#include "ssd/decode-hints.h"
#include "ssd/prefill-groups.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace dsv41_tail;

static void require(bool yes, const char * reason) {
    if (!yes) { throw std::runtime_error(reason); }
}

static void decode_consensus() {
    int32_t out[64];
    int32_t ids[] = {7, 4, 8, 9, 10, 11, 14, 4, 8, 13, 12, 11, 15, 4, 16, 17, 18, 19};
    const int count = dsv41_hints::rank_sum(ids, 3, out);
    require(count == 14 && out[0] == 4 && out[1] == 7 && out[2] == 14 && out[3] == 15 && out[4] == 8,
            "shared hint and original tie order");
    require(dsv41_hints::rank_sum(ids, 1, out) == 0, "single row changed");
    ids[0] = -1;
    require(dsv41_hints::rank_sum(ids, 3, out) == 0, "invalid hint cannot change ordering");
    std::vector<int32_t> wide(42 * 6);
    for (int i = 0; i < 42*6; ++i) { wide[i] = (i % 6 == 5) ? 383 : i; }
    require(dsv41_hints::rank_sum(wide.data(), 42, out) == 64 &&
            out[0] == 383 && out[1] == 0 && out[42] == 246 && out[63] == 121,
            "truncate after collecting all rows, even if a frequent expert ranks last");
}

static void aligned_windows() {
    for (uint32_t micro : {32u, 128u, 511u, 2048u}) {
        for (uint32_t first : {2u, micro}) {
            const uint32_t n = first + 7 * micro;
            uint32_t query = aligned_tail(2, 0, micro, n);
            require(query == micro, "last whole batch");
            for (int layer = 0; layer < 20; ++layer) {
                const uint32_t raw = aligned_tail(query, 127, micro, n);
                // 直接枚举最后一个完整窗口需要的最靠前的输入，前导分片可以不等长。
                const uint32_t earliest = n - query - std::min(n - query, 127u);
                uint32_t begin = 0;
                for (uint32_t edge = first; edge <= earliest; edge += micro) { begin = edge; }
                require(n - raw == begin, "changed history in a retained batch");
                query = raw;
            }
        }
    }
    require(aligned_tail(2, 127, 0, 8192) == 129 &&
            aligned_tail(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX) == UINT32_MAX,
            "unrounded or saturated tail");
}

static void model_shape() {
    for (const uint32_t total : {514u, 637u, 1024u, 2063u, 4096u}) {
        const int count = microbatch_count(total, 512, true);
        uint32_t next = 0;
        for (int i = 0; i < count; ++i) {
            const auto part = microbatch(total, 512, count, i);
            require(part.begin == next && part.end - part.begin >= 2 && part.end - part.begin <= 512 &&
                    (total - part.end) % 512 == 0, "leading fragment or microbatch adjacency");
            next = part.end;
        }
        require(next == total, "missing final token");
    }
    require(!microbatch_count(513, 512, true) && !microbatch_count(4097, 512, true) &&
            !microbatch_count(4098, 512, true) && !microbatch_count(2063, 512, false) &&
            microbatch_count(4096, 512, false) == 8, "short singleton or capacity fallback");
    // 贪心最长合法前缀需访问 22 个专家。等宽的真实 Top-6 允许先单独处理第一行，合并中间三行。
    const int32_t ids[] = {0,1,3,5,8,9, 0,1,2,3,4,9, 0,1,2,3,6,8, 0,1,2,3,4,9, 0,1,3,5,6,9};
    const auto by_union = dsv41_groups::plan(ids, 5, 1, 8);
    require(by_union.count == 3 && by_union.end[0] == 1 && by_union.end[1] == 4 &&
            by_union.end[2] == 5 && by_union.cost == 20, "union partition is not greedy");
    const auto clipped = dsv41_groups::plan(ids, 5, 2, 5);
    require(clipped.count == 3 && clipped.end[0] == 1 && clipped.end[1] == 3 &&
            clipped.end[2] == 5, "clipped microbatches remain indivisible");
    require(dsv41_groups::plan(ids, 5, 2, 384).count == 1 &&
            dsv41_groups::plan(ids, 5, 2, 0).count == 1, "uncapped union stays intact");
    constexpr uint32_t n = 16384;
    const auto shared = plan_cold_tail(n, 20, 128, 0, 2);
    require(shared && shared->layers.front().raw.begin == n - 2542 &&
            shared->layers.front().complete.begin == n - 2415, "wrong two-row closure");
    uint32_t remaining = 8192;
    for (const auto expected : {2048u, 2048u, 1536u, 2560u}) {
        const auto next = prefill_group(remaining, 2560, 2048, 20, 128);
        require(next == expected, "unexpected asymmetric grouping");
        remaining -= next;
    }
    require(!remaining && prefill_group(2561, 2560, 2048, 20, 128) == 128, "tiny remainder");
    require(prefill_group(9340, 4096, 4096, 20, 128) == 4096 &&
            prefill_group(5244, 4096, 4096, 20, 128) == 2684, "tail should fit one pass");
    require(prefill_group(100, 64, 2048, 20, 128) == 64 &&
            prefill_group(0, 2560, 2048, 20, 128) == 0, "ignored admission boundary");
    const auto terminal = plan_cold_tail(n, 20, 128, 0, 1);
    require(terminal && terminal->owner_history.begin == 0 && terminal->owner_history.end == n,
            "shared owner history was shortened");
    require(terminal->layers.front().raw.begin == n - 2541, "wrong terminal closure");
    const auto append = plan_cold_tail(n, 20, 128, 133, 1);
    require(append && append->layers.front().raw.begin == n - 2546, "wrong rollback-and-append closure");
    const auto saved = plan_cold_tail(n, 20, 128, 134, 1);
    require(saved && saved->layers.front().raw.begin == n - 2547 && saved->layers.back().raw.begin == n - 134,
            "wrong observed raw-cache closure");
    uint32_t complete = 0, raw = 0;
    for (const auto & l : saved->layers) {
        complete += l.complete.end - l.complete.begin;
        raw += l.raw.end - l.raw.begin;
    }
    require(complete == 24264 && raw == 26810, "wrong row totals");
}

static void small_dag() {
    for (uint32_t n = 1; n <= 21; ++n) {
        for (uint32_t depth = 1; depth <= 6; ++depth) {
            for (uint32_t window = 1; window <= 7; ++window) {
                for (uint32_t commit = 0; commit <= n + 1; ++commit) {
                    for (uint32_t outputs = 1; outputs <= n; ++outputs) {
                        const auto plan = plan_cold_tail(n, depth, window, commit, outputs);
                        require(bool(plan) && plan->layers.size() == depth, "valid graph rejected");
                        std::vector<bool> wanted(n);
                        for (uint32_t p = n - outputs; p < n; ++p) { wanted[p] = true; }
                        for (uint32_t i = depth; i > 0; --i) {
                            const auto & layer = plan->layers[i-1];
                            std::vector<bool> raw(n);
                            for (uint32_t p = 0; p < n; ++p) {
                                require(wanted[p] == (p >= layer.complete.begin && p < layer.complete.end),
                                        "computed rows do not match DAG");
                                for (uint32_t q = 0; q <= p; ++q) {
                                    raw[q] = raw[q] || (wanted[p] && p - q < window);
                                }
                                raw[p] = raw[p] || n - p <= commit;
                            }
                            for (uint32_t p = 0; p < n; ++p) {
                                require(raw[p] == (p >= layer.raw.begin && p < layer.raw.end),
                                        "raw rows do not match DAG");
                            }
                            wanted = raw;
                        }
                    }
                }
            }
        }
    }
}

using word = uint64_t;
using cells = std::vector<std::optional<word>>;

struct graph_state {
    cells owner;
    std::vector<cells> cache;
    cells output;
};

static word mix(word a, word b) {
    return (a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2))) * 0x100000001b3ull;
}

static word query(const cells & owner, const cells & raw, size_t p, uint32_t window, word residual) {
    const size_t first = p - std::min(p, size_t(window - 1));
    for (size_t i = first; i <= p; ++i) { residual = mix(residual, raw.at(i).value()); }
    word best = 0;
    size_t index = 0;
    for (size_t i = 0; i <= p; ++i) {
        const word score = mix(owner.at(i).value(), p);
        if (!i || score > best) { best = score; index = i; }
    }
    return mix(mix(residual, owner.at(index).value()), owner.at(0).value());
}

static graph_state populate(const std::vector<word> & source, const cold_tail_plan & plan, uint32_t window) {
    const size_t n = source.size();
    graph_state state{cells(n), std::vector<cells>(plan.layers.size(), cells(n)), cells(n)};
    for (size_t i = plan.owner_history.begin; i < plan.owner_history.end; ++i) {
        state.owner.at(i) = mix(source.at(i), i);
    }
    cells incoming(source.begin(), source.end());
    for (size_t j = 0; j < plan.layers.size(); ++j) {
        cells outgoing(n);
        auto & raw = state.cache[j];
        const auto & layer = plan.layers[j];
        for (size_t i = layer.raw.begin; i < layer.raw.end; ++i) {
            raw.at(i) = mix(incoming.at(i).value(), j);
        }
        for (size_t i = layer.complete.begin; i < layer.complete.end; ++i) {
            outgoing.at(i) = query(state.owner, raw, i, window, incoming.at(i).value());
        }
        incoming.swap(outgoing);
    }
    state.output = std::move(incoming);
    return state;
}

static cold_tail_plan full_plan(uint32_t n, uint32_t depth) {
    return {{0, n}, std::vector<layer_rows>(depth, {{0, n}, {0, n}})};
}

static graph_state checkpoint(const graph_state & original, size_t n, size_t raw_rows) {
    graph_state result{original.owner, std::vector<cells>(original.cache.size(), cells(n)), {}};
    const size_t begin = n - std::min(n, raw_rows);
    for (size_t l = 0; l < original.cache.size(); ++l) {
        std::copy(original.cache[l].begin() + begin, original.cache[l].end(), result.cache[l].begin() + begin);
    }
    return result;
}

static word append(graph_state & restored, size_t p, uint32_t window, word input) {
    restored.owner.resize(p);
    restored.owner.push_back(mix(input, p));
    for (size_t j = 0; j < restored.cache.size(); ++j) {
        cells & raw = restored.cache[j];
        raw.resize(p);
        raw.push_back(mix(input, j));
        input = query(restored.owner, raw, p, window, input);
    }
    return input;
}

static void execute_and_restore() {
    size_t checked = 0;
    for (const uint32_t n : {1, 13, 33, 67, 68, 129}) {
        for (const uint32_t depth : {1, 3, 5}) {
            for (const uint32_t window : {1, 2, 7}) {
                std::vector<word> source(n);
                for (size_t i = 0; i < n; ++i) { source[i] = mix(i, n); }
                const auto full = populate(source, full_plan(n, depth), window);
                for (uint32_t dropped = 0; dropped <= std::min(uint32_t(3), n-1); ++dropped) {
                    const size_t keep = window - 1 + dropped;
                    const auto plan = plan_cold_tail(n, depth, window, keep, 1);
                    require(bool(plan), "valid miniature plan rejected");
                    const auto tail = populate(source, *plan, window);
                    require(tail.output.back() == full.output.back(), "wrong last output after pruning");
                    auto old_full = checkpoint(full, n, keep);
                    auto old_tail = checkpoint(tail, n, keep);
                    require(old_full.owner == old_tail.owner && old_full.cache == old_tail.cache, "checkpoint differs");
                    auto more = source;
                    more.resize(n-dropped);
                    for (unsigned step = 0; step < 3; ++step) {
                        const auto next = mix(n, uint64_t(800 + step));
                        const auto resumed = append(old_tail, more.size(), window, next);
                        require(resumed == append(old_full, more.size(), window, next), "restored next position differs");
                        more.push_back(next);
                        const auto rerun = populate(more, full_plan(more.size(), depth), window);
                        require(resumed == rerun.output.back().value(), "resumed output differs from full recompute");
                        const auto final_cache = checkpoint(rerun, more.size(), window-1);
                        require(old_tail.owner == final_cache.owner && checkpoint(old_tail, more.size(), window-1).cache == final_cache.cache,
                                "resumed state differs from full recompute");
                        require(old_full.cache == old_tail.cache, "resumed raw state differs");
                    }
                    ++checked;
                }
            }
        }
    }
    require(checked == 189, "unexpected fixture coverage");
}

static void wrong_plans_are_observed() {
    const std::vector<word> source(41, 5);
    const auto correct = plan_cold_tail(source.size(), 3, 5, 4, 1);
    require(bool(correct), "correct fixture plan missing");
    auto bad_raw = *correct;
    ++bad_raw.layers.front().raw.begin;
    auto bad_owner = *correct;
    bad_owner.owner_history.begin = bad_owner.layers.front().raw.begin;
    for (const auto & p : {bad_raw, bad_owner}) {
        bool missing = false;
        try { (void) populate(source, p, 5); }
        catch (const std::bad_optional_access &) { missing = true; }
        require(missing, "incorrect crop appeared valid");
    }
}

int main() {
    try {
        // 两个合法切点的重复专家数相同。历史等待只改变切点，不改变覆盖范围。
        {
            const int32_t ids[] = {0,1,2,3,4,5, 1,2,3,4,5,6, 2,3,4,5,6,7};
            dsv41_groups::wait_history h;
            h.observe(ids, 1, 600);
            h.observe(ids+12, 1, 6);
            h.us[1]=1; h.us[6]=100;
            const auto plan = dsv41_groups::plan(ids, 3, 1, 7, &h);
            require(plan.count == 2 && plan.end[0] == 1 && plan.end[1] == 3 && plan.predicted_us > 0,
                    "weighted cut must retain the more expensive overlap");
        }
        decode_consensus();
        aligned_windows();
        model_shape();
        small_dag();
        execute_and_restore();
        wrong_plans_are_observed();
        require(!plan_cold_tail(0, 20, 128, 134, 1) && !plan_cold_tail(16384, 0, 128, 134, 1) &&
                !plan_cold_tail(16384, 20, 0, 134, 1) && !plan_cold_tail(17, 20, 128, 0, 0) &&
                !plan_cold_tail(17, 20, 128, 0, 18), "malformed case accepted");
        const auto wide = plan_cold_tail(UINT32_MAX, 2, UINT32_MAX, UINT32_MAX, UINT32_MAX);
        require(wide && wide->layers.front().raw.begin == 0 && wide->layers.front().raw.end == UINT32_MAX,
                "position arithmetic overflowed");
        std::puts("DSV4.1 cold tail shape and independent small DAG agree");
    } catch (const std::exception & err) {
        std::fprintf(stderr, "%s\n", err.what());
        return 1;
    }
}
