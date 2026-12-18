#ifndef SCREAM_PLE_ROWS_HPP
#define SCREAM_PLE_ROWS_HPP

#include <cstdint>

namespace scream {

// Visit bigram and longer heads in table order. Previous tokens are read
// newest first. A missing predecessor or EOS pads that position and all
// older positions with EOS. The current token still participates as given.
template <int Orders, int HeadsPerOrder, typename Previous, typename Visit>
inline void visit_ple_rows(std::int64_t token, std::int64_t eos, const std::uint64_t* multipliers,
                           const std::uint64_t* vocab, const std::uint64_t* offsets,
                           Previous&& previous, Visit&& visit) {
    static_assert(Orders >= 2 && HeadsPerOrder > 0);
    std::uint64_t hash = static_cast<std::uint64_t>(token) * multipliers[0];
    bool pad = false;
    for (int distance = 1; distance < Orders; ++distance) {
        const std::int64_t predecessor = pad ? eos : previous(distance);
        pad = predecessor < 0 || predecessor == eos;
        hash ^= static_cast<std::uint64_t>(pad ? eos : predecessor) * multipliers[distance];
        for (int group = 0; group < HeadsPerOrder; ++group) {
            const int head = (distance - 1) * HeadsPerOrder + group;
            visit(head, hash % vocab[head] + offsets[head]);
        }
    }
}

}  // namespace scream

#endif  // SCREAM_PLE_ROWS_HPP
