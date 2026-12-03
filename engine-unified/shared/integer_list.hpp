#pragma once

#include <charconv>
#include <cstddef>
#include <limits>
#include <string_view>
#include <vector>

namespace scream {

enum class IntegerListFormat { csv, comma_or_space, compact };
enum class IntegerListError { none, empty, invalid, range };

struct IntegerListResult {
    IntegerListError error;
    std::string_view field;
};

constexpr bool list_space(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

// The protocol selects separators and signs. The decoder scans the original
// request and writes into the requested integer representation after checking bounds.
template <IntegerListFormat Format, typename Integer>
IntegerListResult read_integer_list(std::string_view input, std::vector<Integer>& out,
                                    long long minimum = std::numeric_limits<Integer>::min(),
                                    long long maximum = std::numeric_limits<Integer>::max()) {
    static_assert(std::numeric_limits<Integer>::is_integer && std::numeric_limits<Integer>::is_signed);
    out.clear();
    if (input.empty()) return {IntegerListError::empty, {}};
    if (input.size() >= 64) out.reserve(input.size() / 5);
    const char* cursor = input.data();
    const char* const end = cursor + input.size();
    const auto fail = [&](IntegerListError reason, const char* first, const char* last) {
        out.clear();
        return IntegerListResult{reason, std::string_view(first, static_cast<std::size_t>(last - first))};
    };
    while (cursor < end) {
        while (cursor < end && (list_space(*cursor) ||
               (Format == IntegerListFormat::comma_or_space && *cursor == ','))) ++cursor;
        if (cursor == end) {
            if constexpr (Format == IntegerListFormat::compact)
                return fail(IntegerListError::invalid, cursor, cursor);
            break;
        }
        const char* const first = cursor;
        if constexpr (Format != IntegerListFormat::comma_or_space) {
            if (*cursor == '+' && cursor + 1 < end && cursor[1] >= '0' && cursor[1] <= '9') ++cursor;
        }
        long long value = 0;
        const auto parsed = std::from_chars(cursor, end, value);
        const char* const number_end = parsed.ptr;
        cursor = number_end;
        if constexpr (Format == IntegerListFormat::csv)
            while (cursor < end && list_space(*cursor)) ++cursor;
        const bool bad_suffix = cursor < end && *cursor != ',' &&
            (Format == IntegerListFormat::csv || (Format == IntegerListFormat::comma_or_space && !list_space(*cursor)));
        if (parsed.ec != std::errc{} || bad_suffix) {
            const char* last = cursor;
            while (last < end && *last != ',' && !list_space(*last)) ++last;
            return fail(IntegerListError::invalid, first, last);
        }
        if (value < minimum || value > maximum ||
            value < std::numeric_limits<Integer>::min() || value > std::numeric_limits<Integer>::max())
            return fail(IntegerListError::range, first, number_end);
        out.push_back(static_cast<Integer>(value));
        if (cursor < end && *cursor == ',') {
            ++cursor;
            if constexpr (Format == IntegerListFormat::csv) {
                while (cursor < end && list_space(*cursor)) ++cursor;
                if (cursor == end) return fail(IntegerListError::invalid, cursor, cursor);
            }
        }
    }
    return {out.empty() ? IntegerListError::empty : IntegerListError::none, {}};
}

}  // namespace scream
