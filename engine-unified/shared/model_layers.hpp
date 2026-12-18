#pragma once

#include <cstdint>

namespace scream {

struct LayerCacheOffsets {
    std::int64_t attention;
    std::int64_t recurrent;
};

// Every interval ends with one attention layer. Attention and recurrent
// state are each packed in physical-layer order.
struct PeriodicLayerLayout {
    std::int64_t interval;

    constexpr bool uses_attention(std::int64_t layer) const noexcept {
        return layer % interval == interval - 1;
    }

    constexpr LayerCacheOffsets before(std::int64_t layer) const noexcept {
        const auto attention = layer / interval;
        return {attention, layer - attention};
    }
};

}  // namespace scream
