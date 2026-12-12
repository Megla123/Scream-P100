#ifndef SCREAM_GGUF_DIRECTORY_HPP
#define SCREAM_GGUF_DIRECTORY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace scream::gguf {

enum Value : uint32_t { u8, i8, u16, i16, u32, i32, f32, boolean, str, array, u64, i64, f64 };

class Cursor {
public:
    Cursor(const uint8_t* data, size_t size, std::string_view path) : data_(data), size_(size), path_(path) {}

    template <typename T> T read() {
        T value;
        std::memcpy(&value, take(sizeof(T)), sizeof(T));
        return value;
    }

    std::string_view string() {
        const uint64_t length = read<uint64_t>();
        return {reinterpret_cast<const char*>(take(length)), static_cast<size_t>(length)};
    }

    [[noreturn]] void fail(const std::string& reason) const {
        throw std::runtime_error("gguf: " + reason + " in " + std::string(path_));
    }

    void check_count(uint64_t count, size_t item_size) const {
        if (count > remaining() / item_size) fail("truncated header");
    }

    void skip_array(uint64_t count, size_t item_size) {
        check_count(count, item_size);
        offset_ += static_cast<size_t>(count) * item_size;
    }

    size_t position() const { return offset_; }
    size_t remaining() const { return size_ - offset_; }

private:
    const uint8_t* take(uint64_t count) {
        check_count(count, 1);
        const uint8_t* data = data_ + offset_;
        offset_ += static_cast<size_t>(count);
        return data;
    }

    const uint8_t* data_;
    size_t size_;
    std::string_view path_;
    size_t offset_ = 0;
};

inline size_t scalar_size(Value type) {
    switch (type) {
        case u8: case i8: case boolean: return 1;
        case u16: case i16: return 2;
        case u32: case i32: case f32: return 4;
        case u64: case i64: case f64: return 8;
        default: return 0;
    }
}

inline uint64_t read_integer(Cursor& cursor, Value type) {
    switch (type) {
        case u8: case boolean: return cursor.read<uint8_t>();
        case i8: return cursor.read<int8_t>();
        case u16: return cursor.read<uint16_t>();
        case i16: return cursor.read<int16_t>();
        case u32: return cursor.read<uint32_t>();
        case i32: return cursor.read<int32_t>();
        case u64: return cursor.read<uint64_t>();
        case i64: return cursor.read<int64_t>();
        default: cursor.fail("invalid integer type " + std::to_string(type));
    }
}

inline bool floating(Value type) { return type == f32 || type == f64; }
inline double read_float(Cursor& cursor, Value type) {
    return type == f32 ? cursor.read<float>() : cursor.read<double>();
}

struct TensorEntry {
    std::string name;
    std::array<uint64_t, 4> extents{1, 1, 1, 1};
    uint32_t rank = 0;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct Directory {
    uint32_t version;
    uint64_t alignment;
    uint64_t payload_offset;
    std::vector<TensorEntry> tensors;
};

// Keep metadata retention and tensor layout checks in the adapter. Some loaders
// need tokenizer arrays, and some inspect headers before choosing quantization.
template <typename MetadataField, typename Alignment>
Directory read_directory(Cursor& cursor, uint32_t min_version, uint32_t max_version,
                         MetadataField&& metadata_field, Alignment&& alignment) {
    if (cursor.read<uint32_t>() != 0x46554747u) cursor.fail("bad magic");
    const auto version = cursor.read<uint32_t>();
    if (version < min_version || version > max_version)
        cursor.fail("unsupported GGUF version " + std::to_string(version));
    const uint64_t tensor_count = cursor.read<uint64_t>();
    const uint64_t metadata_count = cursor.read<uint64_t>();
    cursor.check_count(metadata_count, sizeof(uint64_t) + sizeof(uint32_t));
    for (uint64_t i = 0; i < metadata_count; ++i) {
        const auto key = cursor.string();
        const auto type = cursor.read<Value>();
        metadata_field(cursor, key, type);
    }

    Directory directory{version, alignment(), 0, {}};
    if (!directory.alignment) cursor.fail("invalid general.alignment");
    cursor.check_count(tensor_count, 3 * sizeof(uint64_t) + 2 * sizeof(uint32_t));
    directory.tensors.reserve(tensor_count);
    for (uint64_t i = 0; i < tensor_count; ++i) {
        auto& tensor = directory.tensors.emplace_back();
        tensor.name = cursor.string();
        tensor.rank = cursor.read<uint32_t>();
        if (tensor.rank < 1 || tensor.rank > tensor.extents.size())
            cursor.fail("invalid rank for tensor " + tensor.name);
        for (uint32_t d = 0; d < tensor.rank; ++d) tensor.extents[d] = cursor.read<uint64_t>();
        tensor.type = cursor.read<uint32_t>();
        tensor.offset = cursor.read<uint64_t>();
    }

    const uint64_t padding = (directory.alignment - cursor.position() % directory.alignment) % directory.alignment;
    if (padding > cursor.remaining()) {
        // A metadata-only shard may end before its aligned data section.
        if (tensor_count != 0) cursor.fail("data section starts past the end of the file");
        directory.payload_offset = cursor.position() + cursor.remaining();
    } else {
        directory.payload_offset = cursor.position() + padding;
    }
    return directory;
}

}  // namespace scream::gguf

#endif
