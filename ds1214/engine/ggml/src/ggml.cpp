// Modified for DS1214 v28 by Sisyphbaous-DT-Project. See the repository NOTICE.
#include "ggml-impl.h"
#include "ggml-ssd/host/io-window.h"
#include <atomic>

static std::atomic<int> ssd_active_io{0};
void ggml_ssd_io_change(int delta) {
    ssd_active_io.fetch_add(delta, std::memory_order_acq_rel);
}
bool ggml_ssd_io_busy() {
    return ssd_active_io.load(std::memory_order_acquire) != 0;
}

#include <cstdlib>
#include <exception>

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();
