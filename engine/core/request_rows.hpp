#ifndef SCREAM_REQUEST_ROWS_HPP
#define SCREAM_REQUEST_ROWS_HPP

namespace scream {

struct BatchRowSpan {
    int owner;  // a slot ID, or the request's ordinal in a row-count array
    int first;
    int count;

    constexpr int end() const noexcept { return first + count; }
    constexpr bool includes_prefix(int kept) const noexcept { return kept >= 1 && kept <= count; }
};

struct DecodeWindowPlan {
    int rows = 0;
    int slots = 0;
    int next_slot = 0;
    bool valid = true;
};

// A runnable slot offers its pending input and any proposed draft rows as one
// span. A span stays intact. The next window can resume after the last slot
// admitted, even if no more rows fit in this one.
template <typename Width, typename Append>
DecodeWindowPlan plan_decode_window(int count, int start, int capacity, Width&& width, Append&& append) {
    DecodeWindowPlan plan{0, 0, start, true};
    int slot = start;
    for (int visited = 0; visited < count; ++visited) {
        const int rows = width(slot);
        const int next = slot + 1 == count ? 0 : slot + 1;
        if (rows > capacity - plan.rows) break;
        if (rows > 0) {
            if (!append(BatchRowSpan{slot, plan.rows, rows})) {
                plan.valid = false;
                break;
            }
            plan.rows += rows;
            ++plan.slots;
            plan.next_slot = next;
        }
        slot = next;
    }
    return plan;
}

// For a fixed group, let earlier slots claim any indivisible spare rows.
constexpr int balanced_spare_rows(int spare, int slots, int ordinal) noexcept {
    return slots > 0 ? spare / slots + (ordinal < spare % slots ? 1 : 0) : 0;
}

// Verifiers consume contiguous request spans. The tensor-split worker has
// counts per request, while the layer worker supplies a slot ID per row.
template <bool Counted>
class BatchRows {
public:
    BatchRows(const int* entries, int size) noexcept : entries_(entries), size_(size > 0 ? size : 0) {}

    class Iterator {
    public:
        Iterator(const int* entries, int size) noexcept : entries_(entries), size_(size) { measure(); }

        bool operator!=(int end) const noexcept { return index_ != end; }

        BatchRowSpan operator*() const noexcept {
            return {Counted ? index_ : entries_[index_], first_, width_};
        }

        void operator++() noexcept {
            first_ += width_;
            index_ += Counted ? 1 : width_;
            measure();
        }

    private:
        void measure() noexcept {
            if (index_ == size_) return;
            if constexpr (Counted) {
                width_ = entries_[index_];
            } else {
                int end = index_ + 1;
                while (end < size_ && entries_[end] == entries_[index_]) ++end;
                width_ = end - index_;
            }
        }

        const int* entries_;
        int size_, index_ = 0, first_ = 0, width_ = 0;
    };

    Iterator begin() const noexcept { return {entries_, size_}; }
    int end() const noexcept { return size_; }

private:
    const int* entries_;
    int size_;
};

inline BatchRows<true> counted_batch_rows(const int* counts, int size) noexcept { return {counts, size}; }
inline BatchRows<false> packed_batch_rows(const int* owners, int size) noexcept { return {owners, size}; }

}  // namespace scream

#endif  // SCREAM_REQUEST_ROWS_HPP
