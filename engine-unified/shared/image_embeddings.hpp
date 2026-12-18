#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace scream {

inline constexpr int32_t sve1_magic = 0x31455653;

struct ImageEmbeddingRecord {
    int32_t rows;
    int32_t grid_x;
    int32_t grid_y;
    std::size_t value_offset;
};

enum class EmbeddingRead { complete, open_failed, invalid_header, too_many_rows, short_payload, nonfinite };
enum class EmbeddingValues { unchecked, finite };

// The image adapters pass regular files with a known extent. Check the extent
// before allocating payload storage, including for the raw Megla protocol.
class EmbeddingFile {
public:
    explicit EmbeddingFile(const std::string& path) : input_(path, std::ios::binary | std::ios::ate) {
        const auto size = input_.tellg();
        if (size < std::streampos(0)) {
            input_.setstate(std::ios::failbit);
            return;
        }
        remaining_ = static_cast<uint64_t>(static_cast<std::streamoff>(size));
        input_.seekg(0);
    }

    explicit operator bool() const { return static_cast<bool>(input_); }
    bool empty() const { return remaining_ == 0; }

    bool read(void* data, std::size_t bytes) {
        if (!has_bytes(bytes) || !input_.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes)))
            return false;
        remaining_ -= bytes;
        return true;
    }

    bool append_rows(std::vector<float>& values, std::size_t rows, std::size_t width) {
        if (width == 0 || rows > (values.max_size() - values.size()) / width)
            return false;
        const std::size_t count = rows * width;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(float) || !has_bytes(count * sizeof(float)))
            return false;
        if (count == 0) return true;
        const auto start = values.size();
        values.resize(start + count);
        if (read(values.data() + start, count * sizeof(float))) return true;
        values.resize(start);
        return false;
    }

private:
    bool has_bytes(std::size_t bytes) const {
        return bytes <= remaining_ && bytes <= static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max());
    }

    std::ifstream input_;
    uint64_t remaining_ = 0;
};

inline EmbeddingRead read_raw_embeddings(const std::string& path, std::size_t rows, std::size_t width,
                                         std::vector<float>& values) {
    values.clear();
    EmbeddingFile file(path);
    if (!file) return EmbeddingRead::open_failed;
    return file.append_rows(values, rows, width) ? EmbeddingRead::complete : EmbeddingRead::short_payload;
}

inline EmbeddingRead read_sve1_embeddings(const std::string& path, std::size_t width, std::size_t remaining_rows,
                                          std::vector<ImageEmbeddingRecord>& records, std::vector<float>& values,
                                          EmbeddingValues policy = EmbeddingValues::unchecked) {
    records.clear();
    values.clear();
    EmbeddingFile file(path);
    if (!file) return EmbeddingRead::open_failed;
    while (!file.empty()) {
        int32_t header[5];
        if (!file.read(header, sizeof(header)) || header[0] != sve1_magic || header[1] <= 0 ||
            header[2] <= 0 || header[3] <= 0 || header[4] <= 0 || static_cast<std::size_t>(header[4]) != width ||
            static_cast<int64_t>(header[2]) * header[3] != header[1])
            return EmbeddingRead::invalid_header;
        const auto count = static_cast<std::size_t>(header[1]);
        if (count > remaining_rows) return EmbeddingRead::too_many_rows;
        const auto start = values.size();
        if (!file.append_rows(values, count, width)) return EmbeddingRead::short_payload;
        if (policy == EmbeddingValues::finite &&
            !std::all_of(values.data() + start, values.data() + values.size(), [](float v) { return std::isfinite(v); }))
            return EmbeddingRead::nonfinite;
        records.push_back({header[1], header[2], header[3], start});
        remaining_rows -= count;
    }
    return EmbeddingRead::complete;
}

inline std::string embedding_error(EmbeddingRead status, std::size_t width, const std::string& path) {
    switch (status) {
        case EmbeddingRead::complete: return {};
        case EmbeddingRead::open_failed: return "cannot open " + path;
        case EmbeddingRead::invalid_header: return "bad embeddings file (expected SVE1 records of width " + std::to_string(width) + ")";
        case EmbeddingRead::too_many_rows: return "the embeddings file has more rows than the prompt";
        case EmbeddingRead::short_payload: return "short embeddings file";
        case EmbeddingRead::nonfinite: return "invalid image embedding values";
    }
    return "invalid embeddings file";
}

// Match image records to contiguous runs of padding in prompt order.
template <typename Token, typename Text, typename Image>
std::string map_image_prompt(const std::vector<Token>& ids, Token pad, const std::vector<ImageEmbeddingRecord>& records,
                             Text&& text, Image&& image) {
    if (!ids.empty() && ids.back() == pad) return "the prompt cannot end in an image";
    std::size_t index = 0;
    for (std::size_t pos = 0; pos < ids.size();) {
        if (ids[pos] != pad) {
            text(pos++);
            continue;
        }
        if (index == records.size()) return "the prompt has more images than the embeddings file";
        const auto& record = records[index];
        const auto count = static_cast<std::size_t>(record.rows);
        if (count > ids.size() - pos ||
            !std::all_of(ids.data() + pos, ids.data() + pos + count, [pad](Token token) { return token == pad; }))
            return "image " + std::to_string(index + 1) + " has " + std::to_string(count) + " rows but fewer image-pad tokens";
        image(pos, record, index++);
        pos += count;
    }
    return index == records.size() ? std::string{} : "the embeddings file has more images than the prompt";
}

}  // namespace scream
