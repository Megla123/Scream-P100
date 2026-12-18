#ifndef SCREAM_PACKED_IQ4_NL_HPP
#define SCREAM_PACKED_IQ4_NL_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace scream {

inline constexpr std::int8_t iq4_nl_codes[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Each GGUF block stores the lower half of the row in the low nibbles.
template <typename DecodeHalf>
inline void decode_iq4_nl(const std::uint8_t* packed, float* output, std::size_t width, DecodeHalf decode_half) {
    constexpr std::size_t block_width = 32;
    constexpr std::size_t half_width = block_width / 2;
    constexpr std::size_t block_bytes = sizeof(std::uint16_t) + half_width;
    const std::size_t blocks = width / block_width;
    for (std::size_t block = 0; block < blocks; ++block, packed += block_bytes, output += block_width) {
        std::uint16_t scale_bits;
        std::memcpy(&scale_bits, packed, sizeof(scale_bits));
        const float scale = decode_half(scale_bits);
        for (std::size_t i = 0; i < half_width; ++i) {
            const auto codes = packed[sizeof(scale_bits) + i];
            output[i] = scale * iq4_nl_codes[codes & 15];
            output[i + half_width] = scale * iq4_nl_codes[codes >> 4];
        }
    }
}

}  // namespace scream

#endif  // SCREAM_PACKED_IQ4_NL_HPP
