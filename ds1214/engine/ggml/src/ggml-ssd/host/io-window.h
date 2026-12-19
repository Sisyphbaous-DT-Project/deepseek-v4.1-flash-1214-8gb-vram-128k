#pragma once
#include "ggml.h"
#include <cstdlib>
#include <cstring>

// 计数器由共享的 ggml-base 持有，CPU 后端和模型库不能各自保存一份。
extern "C" {
GGML_API void ggml_ssd_io_change(int delta);
GGML_API bool ggml_ssd_io_busy(void);
}

inline bool ssd_engram_deadlines() {
    static const bool enabled = [] {
        const char * value = std::getenv("INFERSSD_ENGRAM_WINDOW");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

struct ssd_expert_io_scope {
    bool active = false;
    explicit ssd_expert_io_scope(bool start = false) { set(start); }
    ssd_expert_io_scope(const ssd_expert_io_scope &) = delete;
    ssd_expert_io_scope & operator=(const ssd_expert_io_scope &) = delete;
    void set(bool on) {
        if (on == active || !ssd_engram_deadlines()) { return; }
        ggml_ssd_io_change(on ? 1 : -1);
        active = on;
    }
    ~ssd_expert_io_scope() { set(false); }
};
