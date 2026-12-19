#include "kv_proto.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace kv;
static void check(bool ok, const char *what) { if (!ok) throw std::runtime_error(what); }
static bool near(float a, double b, double eps = 2e-6) { return std::abs(a - b) <= eps; }

static void addresses() {
    std::vector<Half> raw(2 * width + 7), comp(3 * width + 22);
    const Segment r{raw, 2, width + 7}, c{comp, 3, width + 11};
    const std::array ids{INT32_MIN, -1, 1, 2, 4, 5, INT32_MAX, 0, 2};
    const std::array expected{raw.data()+width+7, comp.data(), comp.data()+2*(width+11), raw.data(), comp.data()};
    for (std::size_t i = 0; i < expected.size()-1; ++i) {
        for (std::size_t d = 0; d < width; ++d) expected[i][d] = static_cast<Half>(i*width+d+1);
    }
    std::vector<Half> scratch(5 * width);
    std::array<Row, 5> map{};
    for (const Mode mode : {Mode::direct, Mode::concat, Mode::gather}) {
        const auto p = prepare(mode, r, c, ids, scratch, map);
        check(p.status == Status::ok && p.rows == 5, "resolve: boundaries, skips and duplicate");
        for (std::size_t i = 0; i < map.size(); ++i) {
            check(std::equal(map[i], map[i]+width, expected[i]), "resolve: complete row contents");
            if (mode == Mode::direct) check(map[i] == expected[i], "resolve: direct addresses");
            if (mode == Mode::gather) check(map[i] == scratch.data()+i*width, "resolve: gather addresses");
        }
        if (mode == Mode::concat) {
            check(map[0] == scratch.data()+width && map[1] == scratch.data()+2*width && map[2] == scratch.data()+4*width && map[3] == scratch.data() && map[1] == map[4], "resolve: stitched offsets");
        }
    }
}

static void guard() {
    std::array<Half, width> one{};
    const Segment empty{{}, 0, 0}, r{one, 1, width};
    const std::array<std::int32_t, 1> good{0}, bad{-17};
    std::array<Row, 1> map{{one.data()}};
    check(prepare(Mode::direct, empty, r, good, {}, map).rows == 1 && map[0] == one.data(), "guard: empty raw");
    check(prepare(Mode::gather, r, empty, bad, {}, {}).rows == 0, "guard: empty selection");
    check(prepare(Mode::direct, r, empty, good, {}, {}).status == Status::short_workspace, "guard: short map");
    for (const Mode m : {Mode::concat, Mode::gather}) {
        check(prepare(m, r, empty, good, {}, map).status == Status::short_workspace, "guard: short copy buffer");
    }
    check(prepare(Mode::direct, {one, 1, width-1}, empty, good, {}, map).status == Status::bad_segment, "guard: short stride");
    check(prepare(Mode::direct, {std::span(one).first(width-1), 1, width}, empty, good, {}, map).status == Status::bad_segment, "guard: short segment");
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    check(prepare(Mode::direct, {one, 2, huge}, empty, good, {}, map).status == Status::bad_segment, "guard: overflowing stride");
    check(prepare(Mode::direct, {one, huge, width}, empty, good, {}, map).status == Status::bad_segment, "guard: overflowing rows");
}

static void math() {
    std::array<Half, width> a{}, b{};
    a[0]=0x4000; a[1]=0xbc00; a[2]=0x0001; a[3]=0x8001; // 2, -1, ±2^-24
    b[0]=0x3c00; b[1]=0x4200; b[2]=0x0400; b[3]=0x7bff; // 1, 3, 2^-14, 65504
    const std::array<Row, 3> rows{a.data(), b.data(), a.data()};
    std::array<float, 2*width> q{}, out{};
    q[0]=1; q[width+1]=1;
    std::array<float, 6> logits{}, weights{};
    const std::array sinks{2.0f, -3.0f};
    check(attention(rows, q, sinks, 0.5f, logits, weights, out) == Status::ok, "attention: should succeed");
    const std::array<double, 3> va{2, -1, std::ldexp(1.0, -24)}, vb{1, 3, std::ldexp(1.0, -14)};
    const double s[2][2] = {{1, .5}, {-.5, 1.5}};
    for (std::size_t h = 0; h < 2; ++h) {
        check(near(logits[h], s[h][0]) && near(logits[2+h], s[h][1]) && near(logits[4+h], s[h][0]), "attention: per-head logits, duplicate preserved");
        const double wa=2*std::exp(s[h][0]), wb=std::exp(s[h][1]);
        const double den=wa+wb+std::exp(sinks[h]);
        for (std::size_t d = 0; d < 3; ++d) {
            check(near(out[h*width+d], (wa*va[d]+wb*vb[d])/den, d == 2 ? 1e-10 : 2e-6), "attention: sink denominator and V");
        }
        check(near(out[h*width+3], (wa*(-std::ldexp(1.0,-24))+wb*65504.0)/den, 0.008), "attention: binary16 endpoints");
        check(out[h*width+width-1] == 0, "attention: whole output is initialized");
    }
    for (const auto empty_sink : {std::span<const float>{}, std::span<const float>{sinks}}) {
        check(attention({}, q, empty_sink, 1, {}, {}, out) == Status::ok && std::all_of(out.begin(), out.end(), [](float v){ return v == 0; }), "attention: empty rows, optional sink");
    }
    check(attention(rows, q, {}, 0.5f, logits, weights, out) == Status::ok, "attention: no sink");
    check(near(out[0], (4*std::exp(1.0)+std::exp(0.5))/(2*std::exp(1.0)+std::exp(0.5))), "attention: no sink denominator");
    const std::array big_sink{1000.0f, -1000.0f};
    check(attention(rows, q, big_sink, .5f, logits, weights, out) == Status::ok && out[0] == 0 && std::isfinite(out[width]), "attention: stable finite extreme sinks");
    check(attention(rows, q, sinks, .5f, {}, weights, out) == Status::short_workspace, "attention: short logits buffer");
    check(attention(rows, std::span(q).first(1), sinks, .5f, logits, weights, out) == Status::bad_attention, "attention: incomplete query head");
    check(attention(rows, q, sinks, std::numeric_limits<float>::infinity(), logits, weights, out) == Status::bad_attention, "attention: invalid scale");
}

int main(int argc, char **argv) {
    const std::string_view which = argc > 1 ? argv[1] : "all";
    try {
        if (which == "all" || which == "addresses") addresses();
        if (which == "all" || which == "guard") guard();
        if (which == "all" || which == "math") math();
        std::printf("PASS %.*s\n", int(which.size()), which.data());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
