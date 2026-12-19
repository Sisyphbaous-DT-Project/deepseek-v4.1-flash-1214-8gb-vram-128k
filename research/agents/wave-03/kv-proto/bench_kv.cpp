#include "kv_proto.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include <sys/resource.h>

using namespace kv;
using Clock = std::chrono::steady_clock;
static constexpr std::uint32_t seed = 0x7239d04bu;
static std::uint32_t next(std::uint32_t &s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}
static void fill(std::vector<Half> &v, std::uint32_t &s) {
    for (Half &x : v) {
        const auto bits = next(s);
        x = Half((bits & 0x83ffu) | (11u << 10)); // normal binary16, magnitudes [1/16,1/8)
    }
}
static double decode_ref(Half x) {
    const int e = (x / 1024) % 32;
    const int f = x % 1024;
    return std::ldexp((x >= 32768 ? -1.0 : 1.0) * (e ? f+1024 : f), e ? e-25 : -24);
}
static double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b-a).count();
}
static void require(bool cond, const char *msg) { if (!cond) throw std::runtime_error(msg); }

struct Path { const char *name; Mode mode; bool prebuilt; };
static constexpr std::array paths{Path{"concat", Mode::concat, false}, Path{"direct", Mode::direct, false},
                                  Path{"gather", Mode::gather, false}, Path{"reused_concat", Mode::direct, true}};
struct Case { const char *name; std::size_t raw_rows, comp_rows, heads, reps; bool dense; };
static void run(Case c) {
    constexpr std::size_t n_raw_pick=128, n_comp_pick=512, n=n_raw_pick+n_comp_pick;
    auto rng=seed;
    std::vector<Half> rdata(c.raw_rows*width), cdata(c.comp_rows*width);
    fill(rdata, rng); fill(cdata, rng);
    const Segment raw{rdata, c.raw_rows, width}, comp{cdata, c.comp_rows, width};
    std::vector<std::int32_t> ids;
    ids.reserve(n);
    std::vector<Row> ref_rows;
    ref_rows.reserve(n);
    const auto pick_comp = [&](std::size_t i) {
        if (i==0 || c.dense) return i;
        if (i==1) return c.comp_rows-1;
        const auto step = c.comp_rows / n_comp_pick;
        const auto bucket = 1 + ((i-2)*253 % (n_comp_pick-2));
        return bucket*step + (next(rng) % step);
    };
    const auto append_raw = [&] {
        for (std::size_t i=0; i<n_raw_pick; ++i) {
            const auto j = c.dense ? i : (c.raw_rows-64+i) % c.raw_rows;
            ids.push_back(static_cast<std::int32_t>(j));
            ref_rows.push_back(rdata.data()+j*width);
        }
    };
    if (c.dense) append_raw();
    for (std::size_t i=0; i<n_comp_pick; ++i) {
        const auto j=pick_comp(i);
        ids.push_back(static_cast<std::int32_t>(c.raw_rows+j));
        ref_rows.push_back(cdata.data()+j*width);
    }
    if (!c.dense) append_raw(); // same comp-prefix/raw-suffix order as ggml_top_k_idx
    auto sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    require(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "duplicate synthetic workload IDs");

    std::vector<float> q(c.heads*width), sink(c.heads);
    for (std::size_t h=0; h<c.heads; ++h) {
        for (std::size_t d=0; d<width; ++d) {
            const int z = int(next(rng)%257u)-128;
            q[h*width+d] = float(z)*0x1p-5f + 16.f*float(decode_ref(ref_rows[h][d]));
        }
        sink[h] = h%8==0 ? 8.f : (float(h%19)-9.f)*0.5f;
    }
    const float scale=1.f/std::sqrt(float(width));
    std::vector<double> ref_scores(n*c.heads), ref_v(c.heads*width), ref_decoded(n*width);
    for (std::size_t i=0; i<n; ++i) {
        for (std::size_t d=0; d<width; ++d) ref_decoded[i*width+d]=decode_ref(ref_rows[i][d]);
    }
    for (std::size_t h=0; h<c.heads; ++h) {
        double m=sink[h];
        for (std::size_t i=0; i<n; ++i) {
            double z=0.0;
            for (std::size_t d=0; d<width; ++d) z += double(q[h*width+d])*ref_decoded[i*width+d];
            ref_scores[i*c.heads+h]=z*double(scale);
            m=std::max(m, ref_scores[i*c.heads+h]);
        }
        double den=std::exp(double(sink[h])-m);
        for (std::size_t i=0; i<n; ++i) {
            const double w=std::exp(ref_scores[i*c.heads+h]-m);
            for (std::size_t d=0; d<width; ++d) ref_v[h*width+d] += w*ref_decoded[i*width+d];
            den += w;
        }
        for (std::size_t d=0; d<width; ++d) ref_v[h*width+d] /= den;
    }

    const std::size_t all_rows=c.raw_rows+c.comp_rows;
    std::vector<Half> dense(all_rows*width), packed(n*width), reused(c.dense ? all_rows*width : 0);
    std::vector<float> logits(n*c.heads), weights(n*c.heads), out(c.heads*width);
    std::array<Row, n> map{};
    const Segment empty{{}, 0, 0}, cached{reused, all_rows, width};
    if (c.dense) {
        require(prepare(Mode::concat, raw, comp, ids, reused, map).status==Status::ok, "build cached concat");
    }
    const auto materialize = [&](Path p) {
        return p.prebuilt ? prepare(p.mode, empty, cached, ids, {}, map) :
            prepare(p.mode, raw, comp, ids, p.mode==Mode::concat ? std::span(dense) : p.mode==Mode::gather ? std::span(packed) : std::span<Half>{}, map);
    };
    const auto calculate = [&] { return attention(map, q, sink, scale, logits, weights, out); };
    const std::size_t modes=c.dense ? 4 : 3;
    std::vector<float> concat_logits, concat_out;
    for (std::size_t k=0; k<modes; ++k) {
        auto p=paths[k];
        const auto made=materialize(p);
        require(made.status==Status::ok && made.rows==n, "prepare check");
        for (std::size_t i=0; i<n; ++i) {
            require(std::memcmp(map[i], ref_rows[i], row_bytes)==0, "wrong selected row or order");
            if (p.mode==Mode::direct && !p.prebuilt) require(map[i]==ref_rows[i], "direct returned wrong address");
        }
        require(calculate()==Status::ok, "attention check");
        if (!k) { concat_logits=logits; concat_out=out; }
        const auto vs_ref = [](const auto &a, const auto &b) {
            require(a.size()==b.size(), "array size mismatch");
            double err=0.0;
            for (std::size_t i=0; i<a.size(); ++i) {
                require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite output");
                err=std::max(err, std::fabs(double(a[i])-double(b[i])));
            }
            return err;
        };
        const double e_logit=vs_ref(logits, ref_scores), e_v=vs_ref(out, ref_v);
        const double c_logit=vs_ref(logits, concat_logits), c_v=vs_ref(out, concat_out);
        const bool bitwise=std::memcmp(logits.data(), concat_logits.data(), logits.size()*sizeof(float))==0 &&
                           std::memcmp(out.data(), concat_out.data(), out.size()*sizeof(float))==0;
        std::fprintf(stderr, "validate\t%s\t%s\t%zu\t%.9g\t%.9g\t%.9g\t%.9g\t%d\n", c.name, p.name, n, e_logit, e_v, c_logit, c_v, int(bitwise));
        require(e_logit<=2e-5 && e_v<=2e-6 && bitwise, "numeric equivalence failure");
    }
    std::array<std::size_t, 4> order{0,1,2,3};
    // Consume timed outputs outside clock reads. Reversed/rotated order via all permutations.
    double checksum=0.0;
    for (std::size_t rep=0; rep<c.reps; ++rep) {
        for (std::size_t slot=0; slot<modes; ++slot) {
            const auto p=paths[order[slot]];
            const auto t0=Clock::now();
            const auto made=materialize(p);
            const auto t1=Clock::now();
            const auto rc=calculate();
            const auto t2=Clock::now();
            require(made.status==Status::ok && made.rows==n && rc==Status::ok, "timed invocation failure");
            checksum+=out[(rep*11+slot*13)%out.size()] + logits[(rep*97+slot*3)%logits.size()];
            const std::size_t copy = (p.mode==Mode::concat ? all_rows : p.mode==Mode::gather ? n : 0)*row_bytes;
            std::printf("%s,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.3f,%.3f,%.3f\n", c.name, p.name, rep, slot,
                        c.raw_rows, c.comp_rows, c.heads, n, copy, copy, 2*n*row_bytes, n*sizeof(Row),
                        p.prebuilt ? all_rows*row_bytes : 0, us(t0,t1),us(t1,t2),us(t0,t2));
        }
        std::next_permutation(order.begin(), order.begin()+modes);
    }
    std::fprintf(stderr, "checksum\t%s\t%.12g\n", c.name, checksum);
}

int main() {
    std::fprintf(stderr,"# validate case path live max_abs_logit_fp64 max_abs_out_fp64 max_abs_logit_concat max_abs_out_concat bitwise_concat\nseed\t0x%08x\n", seed);
    std::puts("scenario,path,rep,slot,raw_view_rows,comp_view_rows,heads,live,copy_read_B,copy_write_B,kv_attention_logical_read_B,row_map_B,prebuilt_copy_B_per_direction,prepare_us,attention_us,e2e_us");
    try {
        run({"sparse64k", 256, 65536, 64, 24, false});
        run({"sparse128k", 256, 131072, 64, 24, false});
        run({"dense640_h1", 128, 512, 1, 48, true});
        rusage u{};
        require(getrusage(RUSAGE_SELF, &u)==0, "getrusage failed");
        const double user = double(u.ru_utime.tv_sec) + double(u.ru_utime.tv_usec)*1e-6;
        const double sys = double(u.ru_stime.tv_sec) + double(u.ru_stime.tv_usec)*1e-6;
        std::fprintf(stderr, "usage\tuser_s\t%.6f\tsys_s\t%.6f\tcpu_s\t%.6f\tmaxrss_KiB\t%ld\n", user, sys, user+sys, u.ru_maxrss);
        require(user+sys<20.0 && u.ru_maxrss<512L*1024L, "resource budget exceeded");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
