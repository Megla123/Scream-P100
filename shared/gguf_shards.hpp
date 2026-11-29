#ifndef SCREAM_GGUF_SHARDS_HPP
#define SCREAM_GGUF_SHARDS_HPP

#include <charconv>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace scream::gguf {

enum class ShardSelection { from_first, from_any, from_valid_member };

inline std::optional<std::vector<std::string>> discover_shards(const std::string& model, ShardSelection selection) {
    constexpr size_t suffix_size = 20;   // -00001-of-00002.gguf
    if (model.size() < suffix_size) return std::nullopt;
    const size_t start = model.size() - suffix_size;
    const std::string_view suffix(model.data() + start, suffix_size);
    if (suffix[0] != '-' || suffix.substr(6, 4) != "-of-" || suffix.substr(15) != ".gguf") return std::nullopt;

    unsigned index = 0, total = 0;
    const auto shard = std::from_chars(suffix.data() + 1, suffix.data() + 6, index);
    const auto count = std::from_chars(suffix.data() + 10, suffix.data() + 15, total);
    if (shard.ec != std::errc{} || shard.ptr != suffix.data() + 6 || count.ec != std::errc{} ||
        count.ptr != suffix.data() + 15) return std::nullopt;
    if (selection == ShardSelection::from_first && index != 1) return std::nullopt;
    if (selection == ShardSelection::from_valid_member && (index < 1 || index > total)) return std::nullopt;
    if (total == 0) throw std::runtime_error("gguf: empty shard set in " + model);

    std::vector<std::string> paths;
    paths.reserve(total);
    for (unsigned member = 1; member <= total; ++member) {
        std::string path = model;
        const auto id = std::to_string(member);
        path.replace(start + 1, 5, std::string(5 - id.size(), '0') + id);
        paths.push_back(std::move(path));
    }
    return paths;
}

inline std::vector<std::string> shard_paths(const std::string& model, ShardSelection selection) {
    auto paths = discover_shards(model, selection);
    if (paths) return std::move(*paths);
    return {model};
}

}  // namespace scream::gguf

#endif
