#pragma once

#include "speculative-suffix.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

// One policy per slot. The target verifies all proposals regardless of source.
// Keep measured hardware costs across requests, never a previous user's text
// or acceptance outcomes. Time accounting includes checkpoint and rollback.
struct common_draft_cost {
    enum class source { plain, suffix, dspark };
    enum class mode { cost, suffix, mixed, measured, cost_dp };

    struct sample {
        double mean = 0;
        int weight = 0;
        void add(double value, int history) {
            weight = std::min(history, weight + 1);
            mean += (value - mean) / weight;
        }
    };
    struct survival {
        uint64_t offered = 0, accepted = 0;
        double probability() const { return (double(accepted) + 1) / (double(offered) + 2); }
    };

    mode policy;
    int capacity;
    common_suffix_drafter suffix;
    std::vector<survival> by_position;
    sample plain, verify_extra, draft;
    source last = source::plain;
    int plain_steps = 0, blocks = 0, misses = 0, skip = 0, since_probe = 0;
    double cutoff = 0;
    int remaining = -1, forecast_cap = 0, forecast_choice = 0;
    bool verified = false, first_verification = false;

    common_draft_cost(mode policy, int capacity) : policy(policy), capacity(capacity), by_position(size_t(capacity)) {}

    void begin(const std::vector<int32_t> & prompt, bool reset_cost = false) {
        if (reset_cost) {
            plain = {};
            verify_extra = {};
            draft = {};
        }
        if (policy != mode::cost) { suffix.begin(prompt); }
        std::fill(by_position.begin(), by_position.end(), survival{});
        last = source::plain;
        plain_steps = blocks = misses = skip = since_probe = 0;
        remaining = -1;
        forecast_cap = forecast_choice = 0;
        verified = first_verification = false;
        cutoff = 0;
    }

    const char * label() const {
        return last == source::suffix ? "suffix" : last == source::dspark ? "dspark" : "plain";
    }

    // 位置 i 的前缀存活率 P(接受数 >= i+1)。CP413 的 64 个完整验证块只作一次先验观察。
    double prefix_rate(int i) const {
        static constexpr int counts[] = {58, 49, 44, 39, 32};
        const double prior = i < 5 ? counts[i] / 64.0 : 0.5;
        const auto & seen = by_position[size_t(i)];
        return (double(seen.accepted) + prior) / (double(seen.offered) + 1);
    }

    // 普通一步输出 1 个 token，验证 k 行输出 1 到 k+1 个。设 V(t) 为尚需生成 t 个
    // token 的最小期望耗时。多接受第 j 个草稿能省下 V(t-j)-V(t-j-1)，只加一次存活率。
    // 最后两块按实际剩余上限倒推，长请求用稳定的平均每 token 代价估计未来。
    int cost_width(int floor, int cap, double extra, double setup, const float * confidence, int stride) {
        const int full = std::min(capacity, std::max(cap, forecast_cap));
        if (remaining == 1 || cap < floor || !full) { return 0; }
        std::vector<double> survival(size_t(full), 1.0);
        double expected = 1, steady = plain.mean;
        for (int i = 0; i < full; ++i) {
            survival[size_t(i)] = std::min(i ? survival[size_t(i-1)] : 1.0, prefix_rate(i));
            expected += survival[size_t(i)];
            if (i+1 >= floor) {
                steady = std::min(steady, (plain.mean + setup + (i+1)*extra) / expected);
            }
        }
        const bool terminal = remaining > 0 && remaining <= 2LL*(full+1);
        std::vector<double> future(terminal ? size_t(remaining) : 0, 0.0);
        auto best = [&](int left, int limit, const float * known) {
            double saving = known ? 0 : -setup;
            double gain = 0, prob = 1;
            int chosen = 0;
            for (int i = 0; i < limit && i+1 < left; ++i) {
                double p = survival[size_t(i)];
                if (known && std::isfinite(known[size_t(i)*stride])) {
                    p = std::clamp(double(known[size_t(i)*stride]), 0.0, 1.0);
                }
                prob = std::min(prob, p);
                const double next = terminal ? future[size_t(left-i-1)] - future[size_t(left-i-2)] : steady;
                saving += prob * next - extra;
                if (i+1 >= floor && saving > gain) {
                    gain = saving;
                    chosen = i+1;
                }
            }
            return std::make_pair(gain, chosen);
        };
        if (terminal) {
            for (int t = 1; t < remaining; ++t) {
                future[size_t(t)] = plain.mean + future[size_t(t-1)] - best(t, full, nullptr).first;
            }
        }
        cutoff = std::clamp(extra / steady, 0.0, 1.0);
        const auto decision = best(terminal ? remaining : full+1, std::min(cap, full), confidence);
        if (!confidence) { forecast_choice = decision.second; }
        return decision.second;
    }

    // Maximize predicted emitted tokens per millisecond over permitted prefixes.
    // Token i contributes only if every token through i was accepted. Once the
    // draft was computed its cost is sunk, so compare only the remaining work.
    int width(int floor, int cap, const float * confidence = nullptr, int stride = 1) {
        if (cap < floor || cap <= 0) { return 0; }
        const bool measured = policy == mode::measured || policy == mode::cost_dp;
        if (plain.mean <= 0 || (!measured && (!blocks || !verify_extra.weight)) ||
                (policy == mode::measured && !blocks && !confidence)) { return cap; }
        // CP413 三个任务的首块后中位比，各作一个先验样本；运行时实测逐步接管。
        const double extra = measured ? (0.4411 * plain.mean + verify_extra.mean * verify_extra.weight) /
                (1 + verify_extra.weight) : verify_extra.mean;
        const double setup = measured ? (0.8075 * plain.mean + draft.mean * draft.weight) /
                (1 + draft.weight) : draft.mean;
        if (policy == mode::cost_dp) { return cost_width(floor, cap, extra, setup, confidence, stride); }
        const double fixed = plain.mean + (confidence ? 0 : setup);
        double best = 1.0 / plain.mean;
        int selected = 0;
        double expected = 1, prob = 1;
        for (int i = 0; i < cap; ++i) {
            double p = by_position[size_t(i)].probability();
            if (confidence) {
                const double c = confidence[size_t(i) * stride];
                if (std::isfinite(c)) {
                    // Treat confidence as a soft estimate; a low head score is
                    // not proof a target token will be rejected.
                    p = measured ? std::clamp(c, 0.0, 1.0) : (p + std::clamp(c, 0.0, 1.0)) * 0.5;
                }
            }
            prob = std::min(prob, p);
            expected += prob;
            const double rate = expected / (fixed + (i + 1) * extra);
            if (i + 1 >= floor && rate > best) {
                best = rate;
                selected = i + 1;
            }
        }
        cutoff = std::clamp(best * extra, 0.0, 1.0);
        return selected;
    }

    int propose(const std::vector<int32_t> & prompt, int32_t next, int floor, int cap,
                std::vector<int32_t> & out) {
        last = source::plain;
        cutoff = 0;
        out.clear();
        forecast_choice = 0;
        forecast_cap = std::min(cap, capacity);
        if (cap <= 0 || cap < floor) { return 0; }
        if (policy != mode::cost && suffix.draft(prompt.data(), prompt.size(), next, cap, out, true,
                (policy == mode::measured || policy == mode::cost_dp) ? floor : 0)) {
            last = source::suffix;
            return 0;
        }
        // History proposals use the target's verification capacity. The learned
        // drafter alone is bounded by the number of rows in its noise batch.
        cap = std::min(cap, capacity);
        if (policy == mode::suffix || cap < floor) { return 0; }
        // A cold graph transition is followed by a clean single-row step.
        if (plain_steps < 2) { return 0; }
        ++since_probe;
        if (skip > 0) { --skip; return 0; }
        const int n = width(floor, cap);
        // 没有正收益的宽度时，至少间隔一个完整学习块再探测。
        const bool ending = policy == mode::cost_dp && remaining > 0 && remaining <= 2LL*(capacity+1);
        if (n == 0 && (since_probe <= capacity || ending)) { return 0; }
        since_probe = 0;
        last = source::dspark;
        // Probe at the full available width after a loss, so short proposals
        // cannot permanently hide later positions from the estimator.
        // DSpark 一次产生整块。先决定是否值得调用，再用本次置信度选择实际验证行数。
        return policy == mode::cost_dp || !n ? cap : n;
    }

    void observe(int proposed, int accepted, double elapsed_ms, double draft_ms) {
        first_verification = false;
        if (last == source::suffix) { suffix.on_accept(uint16_t(accepted)); }
        if (elapsed_ms <= 0 || !std::isfinite(elapsed_ms)) { return; }
        if (proposed <= 0 && elapsed_ms > draft_ms) {
            if (++plain_steps > 1) { plain.add(elapsed_ms - draft_ms, capacity); }
        }
        // 历史匹配可以比学习块宽数倍，两者的验证成本不能混合拟合。
        if (last != source::dspark) { last = source::plain; return; }
        // 首个非空验证含专家冷载和图切换，仅记录其接受结果和草稿耗时。
        first_verification = policy == mode::cost_dp && !verified && proposed > 0;
        verified |= proposed > 0;
        if (!first_verification && proposed > 0 && plain.mean > 0 && elapsed_ms >= draft_ms) {
            verify_extra.add(std::max(0.0, (elapsed_ms - draft_ms - plain.mean) / proposed), capacity);
        }
        ++blocks;
        draft.add(draft_ms, capacity);
        for (int i = 0; i < std::min(proposed, capacity); ++i) {
            auto & p = by_position[size_t(i)];
            ++p.offered;
            p.accepted += i < accepted;
        }
        if (!first_verification && plain.mean > 0 && elapsed_ms > (accepted + 1) * plain.mean) {
            // Repay the measured deficit in single-token steps; repeated
            // losses back off exponentially, bounded by one block squared.
            const double debt = elapsed_ms / plain.mean - (accepted + 1);
            const auto limit = int(std::min<int64_t>(int64_t(capacity) * capacity, std::numeric_limits<int>::max()));
            misses = int(std::min<int64_t>(limit, misses ? 2LL * misses : 1));
            skip = int(std::min(double(limit), std::ceil(debt * misses)));
        } else {
            skip = misses = 0;
        }
        last = source::plain;
    }
};
