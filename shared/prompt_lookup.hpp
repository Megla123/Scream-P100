#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>

namespace scream {

struct PromptSuffix {
    std::size_t end = 0;  // the final token of the earlier occurrence
    int length = 0;

    void consider(std::size_t position, int matched, int minimum) {
        if (matched >= minimum && matched > length) {
            end = position;
            length = matched;
        }
    }
};

// Both policies visit candidates newest first. With a fixed-width match,
// finish at the first occurrence. Extend it later only if the draft can use it.
template <typename Candidate, typename Match>
PromptSuffix latest_prompt_suffix(std::size_t count, int width, Candidate&& candidate, Match&& match) {
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t end = candidate(i);
        if (match(end)) return {end, width};
    }
    return {};
}

// Use the indexed candidates in place. The bounded range usually has only a
// few entries and already excludes the cost of scanning the prompt.
template <typename Position, typename Match>
PromptSuffix longest_prompt_suffix(const Position* candidates, std::size_t count, int minimum, int limit, Match&& match) {
    PromptSuffix best;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t end = candidates[i];
        best.consider(end, match(end), minimum);
        if (best.length == limit) break;
    }
    return best;
}

// A scan can skip large runs without constructing a temporary candidate list.
template <typename Next, typename Match>
PromptSuffix longest_prompt_suffix(int minimum, int limit, Next&& next, Match&& match) {
    PromptSuffix best;
    while (const auto end = next()) {
        best.consider(*end, match(*end), minimum);
        if (best.length == limit) break;
    }
    return best;
}

// The caller may already know one or more tail tokens match, for example
// after the tensor-split worker's fixed-width trigram comparison.
template <typename Token, typename Allowed>
int extend_prompt_suffix(const Token* tokens, std::size_t current, std::size_t earlier,
                         int length, int limit, Allowed&& allowed) {
    while (length < limit && static_cast<std::size_t>(length) <= earlier &&
           tokens[earlier - length] == tokens[current - length] && allowed(tokens[earlier - length])) {
        ++length;
    }
    return length;
}

template <typename Tokens, typename Allowed>
auto prompt_continuation_end(const Tokens& tokens, typename Tokens::const_iterator begin,
                             int limit, Allowed&& allowed) {
    const auto count = std::min(static_cast<std::ptrdiff_t>(limit), tokens.end() - begin);
    if (count <= 0) return begin;
    return std::find_if_not(begin, begin + count, allowed);
}

}  // namespace scream
