#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// 单槽服务只在完整请求批次之间选档，不移动已提交的 KV。时长单位均为微秒。
// 常规档与降档共享原本的图尺寸、预算和重试检查。统计不保留用户输入。
struct dsv41_batch_policy {
    struct profile {
        int samples = 0;
        double per_row = 0, error = 0;
        void observe(double sample) {
            if (!samples) { per_row=sample; }
            else {
                error += (std::abs(sample-per_row)-error)/4;
                per_row += (sample-per_row)/4;
            }
            ++samples;
        }
    };
    static int index(int n) { return n==8192 ? 2 : n==4096 ? 1 : n==2048 ? 0 : -1; }
    std::array<profile,3> cost{};
    double setup_us = 0;
    int last = 0, streak = 0, best = 0, evidence = 0;
    int choose(int cap, int remaining, int free_mib, int headroom_mib) {
        if (cap<2048 || remaining<2048) { return std::min(cap, remaining); }
        const int room = free_mib < 0 ? cap : free_mib-headroom_mib < 1024 ? 2048 :
                         free_mib-headroom_mib < 2048 ? 4096 : cap;
        const int bound = std::min({cap,remaining,room,8192});
        const int ceiling = bound>=8192 ? 8192 : bound>=4096 ? 4096 : 2048;
        // 预算、剩余长度和实际获准上限优先。初次从可行的最大档起步。
        if (!last || last>ceiling || index(last)<0) { evidence=0; return ceiling; }
        if (streak<2) { return last; }
        const auto & current=cost[index(last)];
        auto estimate = [&](int width) {
            const auto & p=cost[index(width)];
            const int passes=(remaining+width-1)/width;
            // 未见过更大批时只外推已测的一次准备费用，另计一次迁移。
            const double useful = p.samples ? p.per_row+p.error :
                    current.per_row + current.error;
            return useful*remaining + setup_us*(passes+(width!=last));
        };
        int proposed=last;
        for (int width=2048;width<=ceiling;width*=2) {
            if (width<last && cost[index(width)].samples<2) { continue; }
            if (estimate(width)<estimate(proposed)) { proposed=width; }
        }
        if (proposed==last) { evidence=0; return last; }
        if (proposed!=best) { best=proposed; evidence=0; }
        return ++evidence >= 2 ? proposed : last;
    }
    void observe(int rows, double elapsed_us, double admission_us) {
        if (index(rows)<0 || !(elapsed_us>0) || !std::isfinite(elapsed_us) ||
            !(admission_us>=0) || !std::isfinite(admission_us)) { return; }
        setup_us=setup_us>0 ? (setup_us*3+admission_us)/4 : admission_us;
        cost[index(rows)].observe(elapsed_us/rows);
        if (last!=rows) { last=rows; streak=0; evidence=0; }
        ++streak;
    }
};
