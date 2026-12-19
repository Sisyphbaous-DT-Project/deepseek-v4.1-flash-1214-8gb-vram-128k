#include "kv_proto.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace kv {
static bool shape_ok(Segment s) noexcept {
    if (!s.rows) return true;
    return s.stride >= width && s.backing.size() >= width &&
           s.rows - 1 <= (s.backing.size() - width) / s.stride;
}

Prepared prepare(Mode mode, Segment raw, Segment comp, std::span<const std::int32_t> ids,
                 std::span<Half> scratch, std::span<Row> map) noexcept {
    constexpr std::size_t id_limit = std::numeric_limits<std::int32_t>::max();
    if (!shape_ok(raw) || !shape_ok(comp) || raw.rows > id_limit || comp.rows > id_limit - raw.rows) {
        return {Status::bad_segment, 0};
    }
    const auto total = raw.rows + comp.rows;
    const auto valid = [total](std::int32_t id) { return id >= 0 && std::size_t(id) < total; };
    const auto count = std::size_t(std::count_if(ids.begin(), ids.end(), valid));
    const auto copied = mode == Mode::concat ? total : mode == Mode::gather ? count : 0;
    if (count > map.size() || copied > scratch.size() / width) return {Status::short_workspace, 0};
    const auto at = [](Segment s, std::size_t local) { return s.backing.data() + local * s.stride; };
    if (mode == Mode::concat) {
        const auto copy = [&](Segment s, std::size_t start) {
            if (!s.rows) return;
            if (s.stride == width) {
                std::memcpy(scratch.data() + start*width, s.backing.data(), s.rows*row_bytes);
            } else {
                for (std::size_t i = 0; i < s.rows; ++i) {
                    std::memcpy(scratch.data() + (start+i)*width, at(s, i), row_bytes);
                }
            }
        };
        copy(raw, 0);
        copy(comp, raw.rows);
    }
    std::size_t n = 0;
    for (const auto id : ids) {
        if (!valid(id)) continue;
        const auto j = std::size_t(id);
        Row p = mode == Mode::concat ? scratch.data()+j*width :
                j < raw.rows ? at(raw, j) : at(comp, j-raw.rows);
        if (mode == Mode::gather) {
            auto *dst = scratch.data() + n*width;
            std::memcpy(dst, p, row_bytes);
            p = dst;
        }
        map[n++] = p;
    }
    return {Status::ok, n};
}

static void expand(Row h, float *f) noexcept {
    static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559);
    for (std::size_t d = 0; d < width; ++d) {
        const std::uint32_t x = h[d];
        const auto exp = (x >> 10) & 31u;
        const auto frac = x & 1023u;
        const auto sign = (x & 0x8000u) << 16;
        if (exp == 0) {
            const float sub = static_cast<float>(frac) * 0x1p-24f;
            f[d] = sign ? -sub : sub;
        } else {
            const auto exp32 = exp == 31 ? 255u : exp + 112u;
            f[d] = std::bit_cast<float>(sign | (exp32 << 23) | (frac << 13));
        }
    }
}

static float dot(const float *q, const float *k) noexcept {
    float a = 0, b = 0, c = 0, d = 0;
    for (std::size_t i = 0; i < width; i += 4) {
        a += q[i] * k[i]; b += q[i+1] * k[i+1];
        c += q[i+2] * k[i+2]; d += q[i+3] * k[i+3];
    }
    return (a+b)+(c+d);
}

Status attention(std::span<const Row> rows, std::span<const float> q, std::span<const float> sinks,
                 float scale, std::span<float> logits, std::span<float> weights,
                 std::span<float> out) noexcept {
    const auto heads = q.size() / width;
    if (heads == 0 || heads > max_heads || q.size() % width ||
        (!sinks.empty() && sinks.size() != heads) || !std::isfinite(scale)) return Status::bad_attention;
    if (out.size() < q.size() || rows.size() > logits.size() / heads ||
        rows.size() > weights.size() / heads) return Status::short_workspace;

    std::array<float, max_heads> max{}, sum{};
    for (std::size_t h = 0; h < heads; ++h) max[h] = sinks.empty() ? -INFINITY : sinks[h];
    alignas(64) std::array<float, width> f;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        expand(rows[r], f.data());
        for (std::size_t h = 0; h < heads; ++h) {
            const float z = dot(q.data()+h*width, f.data()) * scale;
            logits[r*heads+h] = z;
            max[h] = std::max(max[h], z);
        }
    }
    for (std::size_t h = 0; h < sinks.size(); ++h) sum[h] = std::exp(sinks[h]-max[h]);
    std::fill_n(out.begin(), q.size(), 0.f);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        expand(rows[r], f.data());
        for (std::size_t h = 0; h < heads; ++h) {
            const float w = std::exp(logits[r*heads+h]-max[h]);
            weights[r*heads+h] = w;
            sum[h] += w;
            float *v = out.data()+h*width;
            for (std::size_t d = 0; d < width; ++d) v[d] += w*f[d];
        }
    }
    for (std::size_t h = 0; h < heads; ++h) {
        const float inv = sum[h] ? 1.f/sum[h] : 0.f;
        for (std::size_t d = 0; d < width; ++d) out[h*width+d] *= inv;
    }
    return Status::ok;
}
}
