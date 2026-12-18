#pragma once

#include "prompt_lookup.hpp"

#include <vector>

namespace scream::inkling {

inline constexpr int max_lookup_match = 16;

// Take tokens following the most recent occurrence of the longest matching text suffix.
template <typename Token>
std::vector<Token> prompt_lookup(const std::vector<Token>& history, int limit, int vocab,
                                 int* match_length = nullptr, int image_token = -1) {
    if (match_length) *match_length = 0;
    if (limit <= 0 || history.size() < 4) return {};
    const auto text_token = [=](Token t) { return t >= 0 && t < vocab && t != image_token; };
    if (!text_token(history.back())) return {};
    const auto current = history.size() - 1;
    const auto tail = history.back();
    auto next = history.rbegin() + 1;
    const auto stop = history.rend() - 2;
    const auto suffix = longest_prompt_suffix(3, max_lookup_match,
        [&]() -> std::optional<std::size_t> {
            next = std::find(next, stop, tail);
            if (next == stop) return std::nullopt;
            const auto end = next.base() - history.begin() - 1;
            ++next;
            return static_cast<std::size_t>(end);
        }, [&](std::size_t end) {
            return extend_prompt_suffix(history.data(), current, end, 1, max_lookup_match, text_token);
        });
    if (!suffix.length) return {};
    if (match_length) *match_length = suffix.length;
    const auto begin = history.begin() + suffix.end + 1;
    return {begin, prompt_continuation_end(history, begin, limit, text_token)};
}

}  // namespace scream::inkling
