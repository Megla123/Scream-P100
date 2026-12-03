#pragma once

#include <algorithm>

namespace scream {

template <typename Position>
struct PrefillSpan {
    Position begin;
    Position end;

    constexpr Position size() const noexcept { return end - begin; }
    constexpr void stop_at(Position position) noexcept {
        if (position > begin && position < end) end = position;
    }
};

template <typename Position>
constexpr PrefillSpan<Position> prefill_span(Position begin, Position end, Position available) noexcept {
    return {begin, begin + std::min(end - begin, available)};
}

constexpr int mixed_prefill_budget(int capacity, int decoding, int concurrent_cap) noexcept {
    const int remaining = capacity - decoding;
    return decoding > 0 && concurrent_cap > 0 ? std::min(remaining, concurrent_cap) : remaining;
}

// Every prefilling slot can advance by at least one row when there is room
// for prompt work. The concurrent cap sets the target for the group.
constexpr int mixed_prefill_share(int budget, int slots) noexcept {
    return budget > 0 && slots > 0 ? std::max(1, budget / slots) : 0;
}

// Return the contiguous span the backend prepared. The first chunk can use a
// separate admission policy. Subsequent chunks need enough remaining rows
// for the same kernel path. A declined chunk stays pending for the next pass.
template <typename Position, typename Prepare>
PrefillSpan<Position> prepare_prefill_chunks(PrefillSpan<Position> prompt, Position chunk_rows,
                                           int max_chunks, Position min_remaining, Prepare&& prepare) {
    Position cursor = prompt.begin;
    if (chunk_rows <= 0) return {prompt.begin, cursor};
    for (int chunk = 0; chunk < max_chunks && cursor < prompt.end; ++chunk) {
        if (chunk > 0 && prompt.end - cursor < min_remaining) break;
        const auto next = prefill_span(cursor, prompt.end, chunk_rows);
        if (!prepare(chunk, next)) break;
        cursor = next.end;
    }
    return {prompt.begin, cursor};
}

enum class PrefillResult { complete, stopped, failed };

// A checkpoint may only be saved once the model has consumed the entire span.
// The save policy decides whether a boundary (including the final one) is kept.
template <typename Position, typename Checkpoints, typename Feed, typename Save>
PrefillResult run_prefill(Position begin, Position end, const Checkpoints& checkpoints, Feed&& feed, Save&& save) {
    const auto advance = [&](Position cut) {
        const auto fed = feed(PrefillSpan<Position>{begin, cut});
        if (fed != PrefillResult::complete) return fed;
        begin = cut;
        return save(cut);
    };
    for (const Position cut : checkpoints) {
        if (cut <= begin || cut >= end) continue;
        const auto result = advance(cut);
        if (result != PrefillResult::complete) return result;
    }
    return begin < end ? advance(end) : PrefillResult::complete;
}

template <typename Position, typename Checkpoints, typename Feed, typename Save>
void prefill_with_checkpoints(Position begin, Position end, const Checkpoints& checkpoints, Feed&& feed, Save&& save) {
    run_prefill(begin, end, checkpoints, [&](PrefillSpan<Position> span) {
        feed(span);
        return PrefillResult::complete;
    }, [&](Position cut) {
        if (cut != end) save(cut);
        return PrefillResult::complete;
    });
}

}  // namespace scream
