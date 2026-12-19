// Compare the native IQ1_S row kernels against the scalar single-column dot kernel
// with real expert weights and full matrix dimensions.
#include "ggml.h"
#include "ggml-cpu.h"
#include "quants.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

static std::vector<uint8_t> load_tensor(const char * path, size_t row_bytes, int & rows) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(bool(file), "cannot open IQ1_S tensor file");
    const auto size = uint64_t(file.tellg());
    require(size > 0 && size % row_bytes == 0, "tensor file size is not a multiple of the IQ1_S row size");
    file.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size), 0);
    file.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(size));
    require(bool(file), "short IQ1_S tensor read");
    rows = int(size / row_bytes);
    return bytes;
}

static std::vector<uint8_t> make_input(int n, int tokens, std::mt19937 & rng) {
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> input(stride * size_t(tokens));
    std::vector<float> values(static_cast<size_t>(n), 0.0f);
    std::normal_distribution<float> sample(0.0f, 0.1f);
    for (int token = 0; token < tokens; ++token) {
        for (auto & value : values) { value = sample(rng); }
        quantize_row_q8_K(values.data(), input.data() + size_t(token) * stride, n);
    }
    return input;
}

static uint64_t check(const std::vector<uint8_t> & weights, int n, int tokens, std::mt19937 & rng) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ1_S, n);
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, n);
    const int rows = int(weights.size() / row_bytes);
    const auto input = make_input(n, tokens, rng);
    uint64_t compared = 0;
    bool nonzero = false;
    for (int row = 0; row < rows; ++row) {
        const void * weight = weights.data() + size_t(row) * row_bytes;
        for (int token = 0; token < tokens; token += 4) {
            const int count = std::min(4, tokens - token);
            const void * x[4];
            float old[4] = {};
            for (int column = 0; column < 4; ++column) {
                x[column] = input.data() + size_t(token + std::min(column, count - 1)) * stride;
            }
            for (int column = 0; column < count; ++column) {
                ggml_vec_dot_iq1_s_q8_K(n, &old[column], 0, weight, 0, x[column], 0, 1);
                nonzero |= old[column] != 0.0f;
            }
            float two[4] = {};
            float four[4] = {};
            ggml_vec_dot_iq1_s_q8_K_2x(n, two + 0, weight, x[0], x[1]);
            ggml_vec_dot_iq1_s_q8_K_2x(n, two + 2, weight, x[2], x[3]);
            ggml_vec_dot_iq1_s_q8_K_4x(n, four, weight, x[0], x[1], x[2], x[3]);
            bool mismatch = false;
            for (int column = 0; column < count; ++column) {
                mismatch |= std::memcmp(&old[column], &two[column], sizeof(float)) != 0;
                mismatch |= std::memcmp(&old[column], &four[column], sizeof(float)) != 0;
            }
            if (mismatch) {
                std::fprintf(stderr, "mismatch n=%d rows=%d tokens=%d row=%d token=%d old=%.9g,%.9g,%.9g,%.9g two=%.9g,%.9g,%.9g,%.9g four=%.9g,%.9g,%.9g,%.9g\n",
                        n, rows, tokens, row, token,
                        old[0], old[1], old[2], old[3], two[0], two[1], two[2], two[3],
                        four[0], four[1], four[2], four[3]);
                throw std::runtime_error("IQ1_S grouped output differs bitwise");
            }
            compared += uint64_t(count);
        }
    }
    require(nonzero, "IQ1_S test outputs are all zero; ggml_cpu_init or weights are wrong");
    return compared;
}

static double bench(const std::vector<uint8_t> & weights, int n, int tokens, int width) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ1_S, n);
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::mt19937 rng(20261216u + unsigned(n) * 13u + unsigned(tokens));
    const auto input = make_input(n, tokens, rng);
    const int rows = 16;
    volatile float checksum = 0.0f;
    int repeats = 0;
    const auto start = std::chrono::steady_clock::now();
    do {
        for (int row = 0; row < rows; ++row) {
            const void * weight = weights.data() + size_t(row) * row_bytes;
            for (int token = 0; token < tokens; token += width) {
                const void * x0 = input.data() + size_t(token) * stride;
                const void * x1 = input.data() + size_t(std::min(token + 1, tokens - 1)) * stride;
                const void * x2 = input.data() + size_t(std::min(token + 2, tokens - 1)) * stride;
                const void * x3 = input.data() + size_t(std::min(token + 3, tokens - 1)) * stride;
                float out[4] = {};
                if (width == 1) {
                    ggml_vec_dot_iq1_s_q8_K(n, out, 0, weight, 0, x0, 0, 1);
                } else if (width == 2) {
                    ggml_vec_dot_iq1_s_q8_K_2x(n, out, weight, x0, x1);
                } else {
                    ggml_vec_dot_iq1_s_q8_K_4x(n, out, weight, x0, x1, x2, x3);
                }
                checksum = checksum + out[0];
            }
        }
        repeats++;
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 0.25);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(checksum != 0.0f, "IQ1_S benchmark outputs are all zero");
    return 1e9 * seconds / (double(repeats) * double(rows) * double(tokens));
}

int main(int argc, char ** argv) {
    try {
        require(argc == 3 || (argc == 4 && !std::strcmp(argv[3], "--bench")),
                "usage: test-ssd-iq1s-gemm WEIGHTS_BIN N_COLUMNS [--bench]");
        ggml_cpu_init();
        const int n = std::atoi(argv[2]);
        require(n > 0 && n % QK_K == 0, "column count must be a positive multiple of 256");
        const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ1_S, n);
        int rows = 0;
        const auto weights = load_tensor(argv[1], row_bytes, rows);
        std::mt19937 rng(20261216u);
        if (argc == 4) {
            for (int tokens : { 16, 64, 256 }) {
                const double one1 = bench(weights, n, tokens, 1);
                const double two1 = bench(weights, n, tokens, 2);
                const double four1 = bench(weights, n, tokens, 4);
                const double four2 = bench(weights, n, tokens, 4);
                const double two2 = bench(weights, n, tokens, 2);
                const double one2 = bench(weights, n, tokens, 1);
                const double one = (one1 + one2) / 2;
                const double two = (two1 + two2) / 2;
                const double four = (four1 + four2) / 2;
                std::printf("IQ1S_BENCH n=%d rows=%d m=%d one_ns=%.3f two_ns=%.3f four_ns=%.3f speedup2=%.4f speedup4=%.4f\n",
                        n, rows, tokens, one, two, four, one / two, one / four);
                std::fflush(stdout);
            }
            return 0;
        }
        uint64_t total = 0;
        for (int tokens : { 1, 2, 3, 4, 5, 8, 17 }) {
            const uint64_t compared = check(weights, n, tokens, rng);
            std::printf("IQ1S_GEMM_BITWISE_OK n=%d rows=%d tokens=%d outputs=%llu\n",
                    n, rows, tokens, (unsigned long long) compared);
            total += compared;
        }
        std::printf("IQ1S_GEMM_TEST_OK outputs=%llu\n", (unsigned long long) total);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "IQ1S_GEMM_TEST_FAILED: %s\n", error.what());
        return 1;
    }
}
