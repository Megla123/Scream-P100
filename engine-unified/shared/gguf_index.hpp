#pragma once

#include "gguf_container.hpp"
#include "gguf_directory.hpp"

namespace scream::gguf {

enum class ArrayMetadata { integers, integers_and_tokens, all };

struct TensorLocation {
    std::string name;
    uint32_t type = 0;
    int n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;
    size_t size = 0;
};

inline void read_array(Cursor& cursor, const std::string& key, Metadata* metadata, ArrayMetadata policy) {
    const auto type = cursor.read<Value>();
    const uint64_t count = cursor.read<uint64_t>();
    if (type == str) {
        cursor.check_count(count, sizeof(uint64_t));
        if (metadata && (policy == ArrayMetadata::all ||
                         (policy == ArrayMetadata::integers_and_tokens && key == "tokenizer.ggml.tokens"))) {
            auto& values = metadata->string_arrays[key];
            values.clear();
            values.reserve(count);
            for (uint64_t i = 0; i < count; ++i) values.emplace_back(cursor.string());
        } else {
            for (uint64_t i = 0; i < count; ++i) cursor.string();
        }
        return;
    }
    const size_t size = scalar_size(type);
    if (!size) cursor.fail("invalid array element type for " + key);
    if (!metadata || (floating(type) && policy != ArrayMetadata::all)) {
        cursor.skip_array(count, size);
        return;
    }
    cursor.check_count(count, size);
    if (floating(type)) {
        auto& values = metadata->float_arrays[key];
        values.resize(count);
        for (auto& value : values) value = read_float(cursor, type);
    } else {
        auto& values = metadata->integer_arrays[key];
        values.resize(count);
        for (auto& value : values) value = read_integer(cursor, type);
    }
}

// Tensor type sizes are supplied by the model adapter, including its private quantizations.
template <typename TypeInfo>
std::vector<TensorLocation> index_shard(const Mapping& file, Metadata* metadata, ArrayMetadata arrays, TypeInfo type_info) {
    Cursor cursor(file.base(), file.size(), file.path());
    uint64_t alignment = 32;
    auto directory = read_directory(cursor, 2, UINT32_MAX, [&](Cursor& field, std::string_view name, Value type) {
        const std::string key(name);
        if (metadata) metadata->keys.insert(key);
        if (type == str) {
            const auto value = field.string();
            if (metadata) metadata->strings[key] = value;
        } else if (type == array) {
            read_array(field, key, metadata, arrays);
        } else if (floating(type)) {
            const auto value = read_float(field, type);
            if (metadata) metadata->floats[key] = value;
        } else {
            const auto value = static_cast<int64_t>(read_integer(field, type));
            if (metadata) metadata->integers[key] = value;
            if (key == "general.alignment") {
                if (value < 1) field.fail("invalid general.alignment");
                alignment = static_cast<uint64_t>(value);
            }
        }
    }, [&] { return alignment; });

    const uint64_t payload_bytes = file.size() - directory.payload_offset;
    std::vector<TensorLocation> tensors;
    tensors.reserve(directory.tensors.size());
    for (auto& entry : directory.tensors) {
        auto& tensor = tensors.emplace_back();
        tensor.name = std::move(entry.name);
        tensor.type = entry.type;
        tensor.n_dims = static_cast<int>(entry.rank);
        uint64_t elements = 1;
        for (uint32_t d = 0; d < entry.rank; ++d) {
            const uint64_t extent = entry.extents[d];
            if (extent < 1 || extent > INT64_MAX || __builtin_mul_overflow(elements, extent, &elements))
                cursor.fail("invalid extent for tensor " + tensor.name);
            tensor.ne[d] = static_cast<int64_t>(extent);
        }
        const auto info = type_info(tensor.type);
        if (__builtin_mul_overflow(elements / info.block, static_cast<uint64_t>(info.bytes), &tensor.size))
            cursor.fail("invalid size for tensor " + tensor.name);
        if (entry.offset > payload_bytes || tensor.size > payload_bytes - entry.offset)
            cursor.fail("data runs past the end of the file for tensor " + tensor.name);
        tensor.offset = directory.payload_offset + entry.offset;
    }
    return tensors;
}

}  // namespace scream::gguf
