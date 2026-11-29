#include "gguf_min.hpp"
#include "../../shared/gguf_index.hpp"
#include "../../shared/gguf_shards.hpp"

#include <algorithm>
#include <stdexcept>

namespace ink2 {

GTypeInfo gtype_info(uint32_t t) {
    switch (t) {
        case G_F32: return {1, 4};
        case G_F16: return {1, 2};
        case G_BF16: return {1, 2};
        case G_I32: return {1, 4};
        case G_Q4_0: return {32, 18};
        case G_Q8_0: return {32, 34};
        case G_IQ4_NL: return {32, 18};
        case G_IQ3_XXS: return {256, 98};
        case G_NVFP4: return {64, 36};
    }
    throw std::runtime_error("gguf_min: tensor type " + std::to_string(t) + " is not known here");
}

size_t GTensor::row_bytes() const {
    const GTypeInfo ti = gtype_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

GgufMin::GgufMin(const std::string& first) {
    const auto paths = scream::gguf::shard_paths(first, scream::gguf::ShardSelection::from_first);
    for (size_t i = 0; i < paths.size(); ++i) load(paths[i], i == 0);
}

void GgufMin::load(const std::string& path, bool meta) {
    const auto& mapping = maps_.emplace_back(path);
    for (auto& location : scream::gguf::index_shard(mapping, meta ? &metadata_ : nullptr,
                                                    scream::gguf::ArrayMetadata::all, gtype_info)) {
        GTensor tensor;
        tensor.name = std::move(location.name);
        tensor.type = location.type;
        tensor.n_dims = location.n_dims;
        std::copy_n(location.ne, 4, tensor.ne);
        tensor.data = mapping.base() + location.offset;
        tensor.nbytes = location.size;
        tensors_[tensor.name] = tensor;
    }
}

const GTensor* GgufMin::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const GTensor& GgufMin::t(const std::string& name) const {
    const GTensor* x = find(name);
    if (!x) throw std::runtime_error("gguf_min: no tensor " + name);
    return *x;
}
bool GgufMin::has(const std::string& key) const {
    return metadata_.integers.count(key) || metadata_.floats.count(key) || metadata_.strings.count(key) || metadata_.integer_arrays.count(key) || metadata_.float_arrays.count(key) || metadata_.string_arrays.count(key);
}
int64_t GgufMin::i(const std::string& key) const {
    auto it = metadata_.integers.find(key);
    if (it == metadata_.integers.end()) throw std::runtime_error("gguf_min: no integer " + key);
    return it->second;
}
double GgufMin::f(const std::string& key) const {
    auto it = metadata_.floats.find(key);
    if (it != metadata_.floats.end()) return it->second;
    return (double) i(key);
}
const std::string& GgufMin::s(const std::string& key) const {
    auto it = metadata_.strings.find(key);
    if (it == metadata_.strings.end()) throw std::runtime_error("gguf_min: no string " + key);
    return it->second;
}
std::vector<uint64_t> GgufMin::ua(const std::string& key) const {
    auto it = metadata_.integer_arrays.find(key);
    if (it == metadata_.integer_arrays.end()) throw std::runtime_error("gguf_min: no integer array " + key);
    return it->second;
}
std::vector<int64_t> GgufMin::ia(const std::string& key) const {
    const auto it = metadata_.integer_arrays.find(key);
    if (it == metadata_.integer_arrays.end()) throw std::runtime_error("gguf_min: no integer array " + key);
    return {it->second.begin(), it->second.end()};
}
std::vector<double> GgufMin::fa(const std::string& key) const {
    auto it = metadata_.float_arrays.find(key);
    if (it == metadata_.float_arrays.end()) throw std::runtime_error("gguf_min: no float array " + key);
    return it->second;
}
const std::vector<std::string>& GgufMin::sa(const std::string& key) const {
    auto it = metadata_.string_arrays.find(key);
    if (it == metadata_.string_arrays.end()) throw std::runtime_error("gguf_min: no string array " + key);
    return it->second;
}

}  // namespace ink2
