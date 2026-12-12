#ifndef SCREAM_PACKED_Q8_HPP
#define SCREAM_PACKED_Q8_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace scream {

// GGUF Q8_0 stores one fp16 scale followed by 32 signed bytes in each block.
// The caller supplies its fp16 conversion and a width divisible by 32.
template <typename DecodeHalf>
inline void decode_q8_0(const std::uint8_t* packed, float* output, std::size_t width, DecodeHalf decode_half) {
    constexpr std::size_t block_width = 32;
    constexpr std::size_t block_bytes = sizeof(std::uint16_t) + block_width;
    const std::size_t blocks = width / block_width;
    for (std::size_t block = 0; block < blocks; ++block, packed += block_bytes, output += block_width) {
        std::uint16_t scale_bits;
        std::memcpy(&scale_bits, packed, sizeof(scale_bits));
        const float scale = decode_half(scale_bits);
        for (std::size_t i = 0; i < block_width; ++i)
            output[i] = scale * static_cast<std::int8_t>(packed[sizeof(scale_bits) + i]);
    }
}

}  // namespace scream

#endif  // SCREAM_PACKED_Q8_HPP
