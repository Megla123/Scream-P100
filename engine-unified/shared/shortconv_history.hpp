#ifndef SCREAM_SHORTCONV_HISTORY_HPP
#define SCREAM_SHORTCONV_HISTORY_HPP

#include <cstddef>

namespace scream {

// The convolution retains the last three raw inputs in oldest-to-newest order.
// Selecting a verified prefix of n rows makes history row r point to n+r in
// the concatenation of the saved history and the accepted input path.
inline constexpr int shortconv_history_rows = 3;

#if defined(__CUDACC__) || defined(__HIPCC__)
template <typename SavedRow, typename AcceptedRow>
__device__ __forceinline__
float shortconv_history_entry(int index, SavedRow saved_row, AcceptedRow accepted_row) {
    return index < shortconv_history_rows ? saved_row(index) : accepted_row(index - shortconv_history_rows);
}
#endif

template <typename AcceptedRow>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
const float* shortconv_history_source(const float* saved_channel, int row_stride, int row, int kept,
                                     AcceptedRow accepted_row) {
    const int index = kept + row;
    if (index < shortconv_history_rows) return saved_channel + static_cast<std::size_t>(index) * row_stride;
    return accepted_row(index - shortconv_history_rows);
}

template <typename AcceptedRow>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void commit_shortconv_history(float* destination, int destination_stride, const float* saved_channel,
                              int saved_stride, int kept, AcceptedRow accepted_row) {
    const float oldest = *shortconv_history_source(saved_channel, saved_stride, 0, kept, accepted_row);
    const float previous = *shortconv_history_source(saved_channel, saved_stride, 1, kept, accepted_row);
    const float latest = *shortconv_history_source(saved_channel, saved_stride, 2, kept, accepted_row);
    destination[0] = oldest;
    destination[destination_stride] = previous;
    destination[2 * destination_stride] = latest;
}

}  // namespace scream

#endif  // SCREAM_SHORTCONV_HISTORY_HPP
