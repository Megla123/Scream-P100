#pragma once

#include <cstddef>

namespace scream {

// The sampler supplies its weights, threshold, and interval convention. A
// fixed rejected proposal may be omitted from the rest of the distribution.
template <bool Inclusive, typename Token>
Token draw_token(const Token* tokens, const double* weights, std::size_t count, double threshold,
                 std::size_t omitted = static_cast<std::size_t>(-1)) {
    double cumulative = 0.0;
    Token last = tokens[0];
    for (std::size_t i = 0; i < count; ++i) {
        if (i == omitted) continue;
        last = tokens[i];
        cumulative += weights[i];
        if (Inclusive ? threshold <= cumulative : threshold < cumulative) return last;
    }
    return last;
}

// Visit one target row at a time. A window has one row for the anchor and one
// for each draft. The last visited row produces the next token.
template <typename VerifyRow>
int verify_speculative_window(int rows, VerifyRow&& verify) {
    if (rows <= 0) return 0;
    for (int row = 0; row + 1 < rows; ++row)
        if (!verify(row, true)) return row + 1;
    verify(rows - 1, false);
    return rows;
}

enum class VerifyRowAction { proceed, stop, invalidate };

struct SpeculativePrefix {
    int forwarded;
    int kept;
    bool valid = true;

    constexpr int discarded() const noexcept { return forwarded - kept; }
    constexpr int last_row() const noexcept { return kept - 1; }

    // The backend owns the snapshot and the data that must be restored.
    // An invalidated window is handled by the caller's full reset.
    template <typename Restore, typename Keep>
    void settle(Restore&& restore, Keep&& keep) const {
        if (!valid) return;
        if (discarded() != 0) restore(kept);
        else keep();
    }
};

template <typename VerifyRow>
SpeculativePrefix verify_speculative_prefix(int rows, VerifyRow&& verify) {
    bool valid = true;
    const int visited = verify_speculative_window(rows, [&](int row, bool has_draft) {
        const auto action = verify(row, has_draft);
        valid = action != VerifyRowAction::invalidate;
        return action == VerifyRowAction::proceed;
    });
    return {rows, valid ? visited : 0, valid};
}

// The device may have already selected each target token. Count only matching
// proposals and leave the final target row available for the bonus token.
template <typename Token, typename CanAccept>
int matched_draft_prefix(const Token* window, const Token* targets, int rows, CanAccept&& can_accept) {
    if (rows < 2) return 0;
    return verify_speculative_window(rows, [&](int row, bool has_draft) {
        return has_draft && window[row + 1] == targets[row] && can_accept(row + 1);
    }) - 1;
}

template <typename Token>
int matched_draft_prefix(const Token* window, const Token* targets, int rows) {
    return matched_draft_prefix(window, targets, rows, [](int) { return true; });
}

// A target-only sampler can reuse a draft when it matches the target draw
// and the request's termination policy allows another row to be visited.
template <typename Select, typename KeepDraft>
int sample_draft_prefix(const int* window, int rows, int& next, Select&& select, KeepDraft&& keep_draft) {
    return verify_speculative_window(rows, [&](int row, bool has_draft) {
        next = select(row);
        return has_draft && next == window[row + 1] && keep_draft(row + 1);
    });
}

}  // namespace scream
