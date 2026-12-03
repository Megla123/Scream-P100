#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace scream {

// Read returns a positive byte count, zero for EOF, or a negative value to
// abandon the input. Line returns false when the transport has all it needs.
template <typename Read, typename Line>
void read_native_lines(Read read, Line line) {
    char buffer[65536];
    std::string pending;
    for (;;) {
        const auto count = read(buffer, sizeof buffer);
        if (count < 0) return;
        if (count == 0) {
            if (!pending.empty()) line(std::move(pending));
            return;
        }
        std::string_view chunk(buffer, static_cast<std::size_t>(count));
        while (!chunk.empty()) {
            const auto delimiter = chunk.find('\n');
            pending.append(chunk.substr(0, delimiter));
            if (delimiter == chunk.npos) break;
            if (!line(std::move(pending))) return;
            pending.clear();
            chunk.remove_prefix(delimiter + 1);
        }
    }
}

}  // namespace scream
