#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>

namespace scream {

// Compare only rows the caller can resume from. The pending input token can
// stay outside that boundary even when the cached text matches the request.
template <typename Prompt, typename Cached>
std::size_t common_token_prefix(const Prompt& prompt, const Cached& cached, std::size_t limit) {
    const std::size_t n = std::min({prompt.size(), cached.size(), limit});
    std::size_t i = 0;
    while (i < n && prompt[i] == cached[i]) ++i;
    return i;
}

template <typename Prompt, typename Cached>
bool is_token_prefix(const Prompt& prompt, const Cached& prefix) {
    return prefix.size() <= prompt.size() && std::equal(prefix.begin(), prefix.end(), prompt.begin());
}

template <typename Prompt, typename Cached>
std::size_t complete_cached_prefix(const Prompt& prompt, const Cached& cached) {
    if (cached.empty() || cached.size() >= prompt.size()) return 0;
    return is_token_prefix(prompt, cached) ? cached.size() : 0;
}

// Compare the ordered metadata of the reused prefix without allocating a
// list. Records outside the prefix are irrelevant, regardless of their order.
template <typename Records, typename InPrefix>
bool prefix_records_match(const Records& records, const Records& expected, InPrefix&& in_prefix) {
    auto next = expected.begin();
    for (const auto& record : records) {
        if (!in_prefix(record)) continue;
        if (next == expected.end() || !(record == *next)) return false;
        ++next;
    }
    return next == expected.end();
}

struct PrefixReuse {
    std::size_t matched = 0;
    std::size_t rows = 0;
    std::optional<std::size_t> checkpoint;
};

enum class ResumePolicy { checkpoint, full_sequence };
enum class CheckpointTie { first, last };

struct CheckpointSelection {
    std::size_t rows;
    std::optional<std::size_t> checkpoint;
};

template <CheckpointTie Tie = CheckpointTie::first, typename Checkpoints, typename RowCount, typename Eligible>
CheckpointSelection select_cached_checkpoint(const Checkpoints& checkpoints, std::size_t live_rows,
                                              RowCount&& checkpoint_rows, Eligible&& eligible) {
    CheckpointSelection best{live_rows, std::nullopt};
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
        const auto& checkpoint = checkpoints[i];
        const std::size_t rows = checkpoint_rows(checkpoint);
        if (rows < best.rows || (Tie == CheckpointTie::first && rows == best.rows)) continue;
        if (!eligible(checkpoint, rows)) continue;
        best.rows = rows;
        best.checkpoint = i;
    }
    return best;
}

template <typename Checkpoints, typename RowCount>
PrefixReuse reuse_cached_prefix(std::size_t matched, std::size_t cached_rows, std::size_t resume_limit,
                               const Checkpoints& checkpoints, RowCount&& checkpoint_rows, ResumePolicy policy) {
    const std::size_t limit = std::min(matched, resume_limit);
    if (policy == ResumePolicy::full_sequence && limit == cached_rows) return {matched, limit, std::nullopt};
    const auto best = select_cached_checkpoint<CheckpointTie::last>(checkpoints, 0,
        checkpoint_rows, [&](const auto&, std::size_t rows) { return rows <= limit; });
    return {matched, best.rows, best.checkpoint};
}

struct ParkedReuse {
    std::size_t index;
    PrefixReuse reuse;
};

enum class ParkedOrder { forward, reverse };

// A parked sequence wins only when it saves more rows than the live sequence.
// Keep the first suitable parked entry in the caller's traversal order on a tie.
template <ParkedOrder Order = ParkedOrder::forward, typename Parked, typename Plan>
std::optional<ParkedReuse> choose_parked_prefix(const Parked& parked, std::size_t live_rows, Plan&& plan) {
    std::optional<ParkedReuse> best;
    std::size_t rows = live_rows;
    for (std::size_t offset = 0, count = parked.size(); offset < count; ++offset) {
        const std::size_t i = Order == ParkedOrder::forward ? offset : count - offset - 1;
        const PrefixReuse candidate = plan(parked[i]);
        if (candidate.rows <= rows) continue;
        best = ParkedReuse{i, candidate};
        rows = candidate.rows;
    }
    return best;
}

}  // namespace scream
