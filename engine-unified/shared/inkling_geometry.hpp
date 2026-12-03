#pragma once

#include "inkling_loop.hpp"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace scream::inkling {

struct ModelGeometry {
    LoopSchedule loop = inkling2_mini;
    int hidden = 2304;
    int expert_width = 1152;
    int heads = 24;
    int kv_heads = 8;
    int head_width = 128;
    int experts = 128;
    int experts_per_token = 8;
    int sliding_window = 1024;
    int relative_width = 16;
    int relative_extent = 1024;
    int convolution_width = 4;
    int residual_block_layers = 6;
    int gate_rank = 64;
    int padded_vocabulary = 201024;
    int vocabulary = 200058;
    int log_scale_floor = 8192;
    float rms_epsilon = 1e-6f;
    float qk_clip = 22.627416997969522f;
    float relative_clip = 8.0f;
    float log_scale_alpha = 0.1f;
    float gate_softcap = 4.0f;
    float up_softcap = 25.0f;
    float route_scale = 8.0f;
    float logit_softcap = 30.0f;
};

inline constexpr ModelGeometry inkling2_mini_geometry{};

enum class GgufFields { v1, portable };

// Normalize the two GGUF name sets at load time. The fixed v1 kernels require
// the original fields. Portable loaders also support sparse or aliased metadata.
template <typename Lookup>
ModelGeometry read_gguf_geometry(const std::string& architecture, GgufFields fields, bool merged_layout,
                                 std::optional<uint64_t> token_tensor_vocabulary, Lookup&& lookup) {
    const bool v1 = fields == GgufFields::v1;
    if (architecture != "inkling2_loop" && (v1 || architecture != "inkling2"))
        throw std::invalid_argument("unsupported Inkling GGUF architecture " + architecture);

    const std::string prefix = architecture + ".";
    auto number = [&](std::initializer_list<const char*> names, double fallback, bool integral) {
        if (v1) {
            const std::string key = prefix + *(names.end() - 1);
            if (const auto value = lookup(key, integral)) return *value;
            throw std::invalid_argument("missing GGUF field " + key);
        }
        for (const char* name : names) {
            if (const auto value = lookup(prefix + name, integral)) return *value;
        }
        return fallback;
    };
    auto dimension = [&](std::initializer_list<const char*> names, int fallback, int min = 1) {
        const double value = number(names, fallback, true);
        if (!std::isfinite(value) || value != std::trunc(value) || value < min || value > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid GGUF integer field " + prefix + *names.begin());
        return static_cast<int>(value);
    };
    auto scalar = [&](std::initializer_list<const char*> names, float fallback) {
        const double value = number(names, fallback, false);
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::invalid_argument("invalid GGUF numeric field " + prefix + *names.begin());
        return static_cast<float>(value);
    };

    ModelGeometry model = inkling2_mini_geometry;
    auto& loop = model.loop;
    const int blocks = dimension({"block_count"}, inkling2_mini.visit_count());
    loop.core_begin = dimension({"loop.core_start", "loop.start"}, loop.core_begin, 0);
    loop.core_end = dimension({"loop.core_end", "loop.end"}, loop.core_end, 0);
    loop.passes = dimension({"num_loops", "loop.count"}, loop.passes);
    if (loop.core_end < loop.core_begin) throw std::invalid_argument("invalid Inkling loop bounds");
    const int64_t extra = static_cast<int64_t>(loop.passes - 1) * (loop.core_end - loop.core_begin);
    // Merged mainline and Megla store physical layers. Older portable GGUFs
    // can store virtual visits, including the repeated core layers.
    const bool physical_count = merged_layout || architecture == "inkling2_loop" ||
                                blocks <= static_cast<int64_t>(loop.core_end) + 6;
    const int64_t physical = physical_count ? blocks : blocks - extra;
    if (physical <= 0) throw std::invalid_argument("invalid Inkling physical layer count");
    loop.physical_layers = static_cast<int>(physical);
    if (!loop.valid()) throw std::invalid_argument("invalid Inkling loop geometry");

    model.hidden = dimension({"embedding_length"}, model.hidden);
    model.expert_width = dimension({"expert_feed_forward_length"}, model.expert_width);
    model.experts = dimension({"expert_count"}, model.experts);
    model.experts_per_token = dimension({"expert_used_count"}, model.experts_per_token);
    if (!v1) {
        model.heads = dimension({"attention.head_count"}, model.heads);
        model.kv_heads = dimension({"attention.head_count_kv"}, model.kv_heads);
        model.head_width = dimension({"attention.key_length"}, model.head_width);
    }
    model.sliding_window = dimension({"attention.sliding_window"}, model.sliding_window);
    model.relative_width = dimension({"d_rel", "attention.relative_length"}, model.relative_width);
    model.relative_extent = dimension({"rel_extent", "attention.relative_extent"}, model.relative_extent);
    model.convolution_width = dimension({"shortconv_kernel", "shortconv.l_cache"}, model.convolution_width);
    model.residual_block_layers = dimension({"attn_res.block_size"}, model.residual_block_layers);
    model.gate_rank = dimension({"loop.gate_rank"}, model.gate_rank);
    model.vocabulary = dimension({"unpadded_vocab_size", "vocab_size_unpadded"}, model.vocabulary);
    if (v1) {
        model.padded_vocabulary = dimension({"vocab_size"}, model.padded_vocabulary);
    } else if (token_tensor_vocabulary) {
        if (*token_tensor_vocabulary < 1 || *token_tensor_vocabulary > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid Inkling token embedding vocabulary");
        model.padded_vocabulary = static_cast<int>(*token_tensor_vocabulary);
    }
    if (model.experts_per_token > model.experts || model.vocabulary > model.padded_vocabulary)
        throw std::invalid_argument("inconsistent Inkling expert or vocabulary counts");

    model.log_scale_floor = dimension({"log_scaling_n_floor", "attention.log_scale_floor"}, model.log_scale_floor, 0);
    model.rms_epsilon = scalar({"attention.layer_norm_rms_epsilon"}, model.rms_epsilon);
    model.qk_clip = scalar({"qk_clip_threshold", "attention.qk_clip"}, model.qk_clip);
    model.relative_clip = scalar({"rel_clip_threshold", "attention.relative_clip"}, model.relative_clip);
    model.log_scale_alpha = scalar({"log_scaling_alpha", "attention.log_scale_alpha"}, model.log_scale_alpha);
    model.gate_softcap = scalar({"mlp_gate_softcap", "activation.situ_beta"}, model.gate_softcap);
    model.up_softcap = scalar({"mlp_up_softcap", "activation.situ_linear_beta"}, model.up_softcap);
    model.route_scale = scalar({"expert_weights_scale"}, model.route_scale);
    model.logit_softcap = scalar({"final_logit_softcapping"}, model.logit_softcap);
    return model;
}

}  // namespace scream::inkling
