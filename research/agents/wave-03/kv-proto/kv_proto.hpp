#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace kv {
inline constexpr std::size_t width = 512;
inline constexpr std::size_t max_heads = 64;
using Half = std::uint16_t;
using Row = const Half *;
inline constexpr std::size_t row_bytes = width * sizeof(Half);

struct Segment {
    std::span<const Half> backing;
    std::size_t rows;
    std::size_t stride; // in Half elements, not bytes
};
enum class Mode { concat, direct, gather };
enum class Status { ok, bad_segment, short_workspace, bad_attention };
struct Prepared { Status status; std::size_t rows; };

// All spans must remain alive and disjoint from writable workspace until attention returns.
// IDs are in [raw; comp] view coordinates. Invalid IDs are skipped; duplicates keep their order.
// Non-ok returns no rows. On success the first Prepared::rows entries of map are initialized.
Prepared prepare(Mode mode, Segment raw, Segment comp, std::span<const std::int32_t> ids,
                 std::span<Half> scratch, std::span<Row> map) noexcept;

// Each row is shared K==V and has 512 host-order binary16 words. Input components, logits
// and sink logits must be finite. Q/out are [head][512]; logits/weights are [row][head].
// Weights are exp(logit-max), before normalization. Empty sinks means no sink.
Status attention(std::span<const Row> rows, std::span<const float> q, std::span<const float> sinks,
                 float scale, std::span<float> logits, std::span<float> weights,
                 std::span<float> out) noexcept;
}
