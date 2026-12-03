#include "../shared/inkling_geometry.hpp"
#include "../shared/shortconv_history.hpp"

#include <array>
#include <cstdio>
#include <map>
#include <vector>

using scream::inkling::GgufFields;
using scream::inkling::LayerVisit;
using scream::inkling::LoopSchedule;
using scream::inkling::inkling2_mini;
using scream::inkling::read_gguf_geometry;

static bool check_gguf_geometry() {
    std::map<std::string, double> fields;
    const auto lookup = [&](const std::string& name, bool) -> std::optional<double> {
        const auto it = fields.find(name);
        if (it == fields.end()) return std::nullopt;
        return it->second;
    };
    fields = {
        {"inkling2.block_count", 48}, {"inkling2.loop.count", 2}, {"inkling2.num_loops", 3},
        {"inkling2.loop.core_start", 6}, {"inkling2.loop.core_end", 18},
        {"inkling2.attention.head_count_kv", 12}, {"inkling2.log_scaling_alpha", 0.5},
    };
    const auto virtual_count = read_gguf_geometry("inkling2", GgufFields::portable, false, 201088, lookup);
    if (virtual_count.loop.physical_layers != 24 || virtual_count.loop.visit_count() != 48 ||
        virtual_count.kv_heads != 12 || virtual_count.log_scale_alpha != 0.5f ||
        virtual_count.padded_vocabulary != 201088) return false;
    fields["inkling2.block_count"] = 24;
    const auto physical_count = read_gguf_geometry("inkling2", GgufFields::portable, true, std::nullopt, lookup);
    if (physical_count.loop.physical_layers != 24 || physical_count.loop.visit_count() != 48 ||
        physical_count.padded_vocabulary != 201024 || physical_count.vocabulary != 200058) return false;

    fields.clear();
    const std::pair<const char*, double> v1_fields[] = {
        {"block_count", 24}, {"loop.start", 6}, {"loop.end", 18}, {"loop.count", 3},
        {"embedding_length", 2304}, {"expert_feed_forward_length", 1152}, {"expert_count", 128},
        {"expert_used_count", 8}, {"attention.sliding_window", 1024}, {"attention.relative_length", 16},
        {"attention.relative_extent", 1024}, {"shortconv.l_cache", 4}, {"attn_res.block_size", 6},
        {"loop.gate_rank", 64}, {"vocab_size_unpadded", 200058}, {"vocab_size", 201024},
        {"attention.log_scale_floor", 8192}, {"attention.layer_norm_rms_epsilon", 1e-6},
        {"attention.qk_clip", 22.627416997969522}, {"attention.relative_clip", 8},
        {"attention.log_scale_alpha", 0.1}, {"activation.situ_beta", 4}, {"activation.situ_linear_beta", 25},
        {"expert_weights_scale", 8}, {"final_logit_softcapping", 30},
    };
    for (const auto& [name, value] : v1_fields) fields.emplace(std::string("inkling2_loop.") + name, value);
    fields["inkling2_loop.num_loops"] = 1;
    const auto v1 = read_gguf_geometry("inkling2_loop", GgufFields::v1, false, std::nullopt, lookup);
    if (v1.loop.visit_count() != 48 || v1.hidden != 2304 || v1.experts_per_token != 8 ||
        v1.qk_clip != 22.627416997969522f || v1.log_scale_alpha != 0.1f) return false;
    fields.erase("inkling2_loop.loop.count");
    try {
        read_gguf_geometry("inkling2_loop", GgufFields::v1, false, std::nullopt, lookup);
        return false;
    } catch (const std::invalid_argument&) {
    }
    fields.clear();
    const std::pair<const char*, double> invalid[] = {
        {"embedding_length", 2304.5}, {"num_loops", std::numeric_limits<int>::max()},
        {"expert_used_count", 129}, {"loop.core_end", 25},
        {"expert_weights_scale", std::numeric_limits<double>::infinity()},
    };
    for (const auto& [name, value] : invalid) {
        fields = {{"inkling2.block_count", 24}, {std::string("inkling2.") + name, value}};
        try {
            read_gguf_geometry("inkling2", GgufFields::portable, true, std::nullopt, lookup);
            return false;
        } catch (const std::invalid_argument&) {
        }
    }
    return true;
}

static bool check_shortconv_history() {
    constexpr int width = 5;
    std::array<float, 3 * width> saved{};
    std::array<float, 16 * width> staged{};
    for (size_t i = 0; i < saved.size(); ++i) saved[i] = static_cast<float>(i);
    for (size_t i = 0; i < staged.size(); ++i) staged[i] = static_cast<float>(i + saved.size());

    for (const auto& path : {std::array<int, 8>{0, 1, 2, 3, 4, 5, 6, 7},
                             std::array<int, 8>{0, 2, 4, 6, 9, 10, 12, 15}}) {
        auto expected = saved;
        for (int kept = 0; kept <= static_cast<int>(path.size()); ++kept) {
            auto in_place = saved;
            for (int c = 0; c < width; ++c)
                for (int row = 0; row < 3; ++row) {
                    const auto accepted = [&](int index) { return staged.data() + path.at(index) * width + c; };
                    const auto index = row * width + c;
                    in_place[index] = *scream::shortconv_history_source(in_place.data() + c, width, row, kept, accepted);
                    if (in_place[index] != expected[index] ||
                        *scream::shortconv_history_source(saved.data() + c, width, row, kept, accepted) != expected[index])
                        return false;
                }
            if (kept < static_cast<int>(path.size()))
                for (int c = 0; c < width; ++c) {
                    expected[c] = expected[width + c];
                    expected[width + c] = expected[2 * width + c];
                    expected[2 * width + c] = staged[path[kept] * width + c];
                }
        }
    }
    // Flash-Next layer histories store a channel's three inputs together.
    // A single kept row shifts that channel in place without touching others.
    std::array<float, 6> channel_major{1, 2, 3, 4, 5, 6};
    const float input[] = {7, 8};
    for (int channel = 0; channel < 2; ++channel) {
        float* history = channel_major.data() + channel * 3;
        scream::commit_shortconv_history(history, 1, history, 1, 1,
            [&](int row) { return input + row * 2 + channel; });
    }
    return channel_major == std::array<float, 6>{2, 3, 7, 5, 6, 8};
}

static bool check_depth_passes() {
    using namespace scream::inkling;
    using Row = std::vector<int>;
    using Blocks = std::vector<Row>;
    for (int passes = 1; passes <= inkling2_mini.passes; ++passes) {
        const LoopSchedule schedule{24, 6, 18, passes};
        const auto program = compile_layer_program<48>(schedule, [](LayerVisit visit) { return visit.index; });
        HostDepthPass<Row, Blocks> host;
        DepthPassState<int> device;
        Row current{0};
        Blocks blocks;
        int visits = 0, boundaries = 0;
        bool matched = true;
        program.run([&](bool repeated) {
            matched &= visits == 6 + 12 * boundaries && repeated == (boundaries != 0);
            int next_operation = 0;
            device.begin(repeated, static_cast<int>(blocks.size()), [&](int saved) {
                matched &= saved == 1 && next_operation++ == 0;
            }, [&](DepthBankRange<int> bank) {
                matched &= bank.begin == 2 && bank.end == 3 && next_operation++ == 0;
            }, [&](int restored) {
                matched &= restored == 1 && next_operation++ == 1;
            });
            matched &= next_operation == (repeated ? 2 : 1);
            host.begin(repeated, current, blocks);
            matched &= current == Row{6} && blocks == Blocks{{0}};
            if (repeated) matched &= host.bank() == Blocks{{visits - 6}} && host.bank_output() == Row{visits};
            ++boundaries;
        }, [&](const LayerStep& step) {
            matched &= step.slot == visits;
            if (step.layer % inkling2_mini_geometry.residual_block_layers == 0) blocks.push_back(current);
            current[0] = ++visits;
        });
        if (!matched || visits != schedule.visit_count() || boundaries != passes) return false;
    }

    HostDepthPass<Row, Blocks> host;
    Row current{10};
    Blocks blocks;
    host.begin(false, current, blocks);
    current[0] = 20;
    host.begin(true, current, blocks);
    return blocks.empty() && host.bank().empty() && host.bank_output() == Row{20} && current == Row{10};
}

int main() {
    // Compare the actual callback order and both cache layouts with the original layer sequence.
    constexpr std::array<int, 12> core{6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    constexpr std::array<int, 6> coda{18, 19, 20, 21, 22, 23};
    for (int passes = 1; passes <= 3; ++passes) {
        const LoopSchedule schedule{24, 6, 18, passes};
        const int slots = 24 + (passes - 1) * 12;
        if (!schedule.fits_trained_slots(inkling2_mini) || schedule.visit_count() != slots) return 1;

        std::vector<int> layers{0, 1, 2, 3, 4, 5};
        std::vector<int> pass_at(6, 0);
        for (int pass = 0; pass < passes; ++pass) {
            layers.insert(layers.end(), core.begin(), core.end());
            pass_at.insert(pass_at.end(), core.size(), pass);
        }
        layers.insert(layers.end(), coda.begin(), coda.end());
        pass_at.insert(pass_at.end(), coda.size(), 0);

        const auto megla_program = scream::inkling::compile_layer_program<inkling2_mini.visit_count()>(
            schedule, [&](LayerVisit visit) { return schedule.physical_first_slot(visit); });
        const auto strata_program = scream::inkling::compile_layer_program<inkling2_mini.visit_count()>(
            schedule, [&](LayerVisit visit) { return schedule.trained_slot(visit, inkling2_mini); });
        if (megla_program.count != slots || strata_program.count != slots) return 1;

        int seen = 0, boundaries = 0;
        std::vector<bool> allocated(slots);
        std::array<bool, inkling2_mini.visit_count()> cuda_slots{};
        const bool completed = schedule.walk([&](LayerVisit visit) {
            if (seen >= slots || visit.index != seen || visit.layer != layers[seen] ||
                visit.starts_pass != (layers[seen] == 6) ||
                visit.pass != pass_at[seen]) return false;
            const int slot = schedule.physical_first_slot(visit);
            if (slot < 0 || slot >= slots || allocated[slot] ||
                schedule.layer_for_physical_first_slot(slot) != visit.layer) return false;
            allocated[slot] = true;
            const int megla_slot = visit.pass == 0 ? visit.layer : 24 + 12 * (visit.pass - 1) + visit.layer - 6;
            const int strata_slot = visit.layer < 18 ? seen : 42 + visit.layer - 18;
            const int trained_slot = schedule.trained_slot(visit, inkling2_mini);
            if (trained_slot != strata_slot || cuda_slots[trained_slot]) return false;
            cuda_slots[trained_slot] = true;
            for (const auto& step : {megla_program[seen], strata_program[seen]}) {
                if (step.layer != layers[seen] || step.repeated != (pass_at[seen] > 0) ||
                    step.starts_pass != (layers[seen] == 6)) return false;
            }
            if (megla_program[seen].slot != megla_slot || strata_program[seen].slot != strata_slot) return false;
            ++seen;
            return slot == megla_slot;
        }, [&](int pass) {
            if (pass == boundaries && seen == 6 + 12 * pass) ++boundaries;
        });
        if (!completed || seen != slots || boundaries != passes) {
            std::fprintf(stderr, "Inkling visit or cache layout differs at %d pass(es)\n", passes);
            return 1;
        }
        for (int slot = 0; slot < inkling2_mini.visit_count(); ++slot) {
            if (schedule.uses_trained_slot(slot, inkling2_mini) != cuda_slots[slot]) return 1;
        }
        if (schedule.uses_trained_slot(-1, inkling2_mini) ||
            schedule.uses_trained_slot(inkling2_mini.visit_count(), inkling2_mini)) return 1;
    }
    const LoopSchedule invalid[] = {
        {24, -1, 18, 1}, {24, 18, 6, 1}, {24, 6, 25, 1}, {24, 6, 18, 0},
        {24, 6, 18, std::numeric_limits<int>::max()}, {24, 6, 6, 2},
    };
    for (const auto& schedule : invalid) if (schedule.valid()) return 1;
    if (scream::inkling::compile_layer_program<47>(inkling2_mini, [](LayerVisit) { return 0; }).count != 0) return 1;
    if (LoopSchedule{24, 6, 18, 4}.fits_trained_slots(inkling2_mini)) return 1;
    if (LoopSchedule{24, 7, 18, 3}.fits_trained_slots(inkling2_mini)) return 1;

    int seen = 0, boundaries = 0;
    if (inkling2_mini.walk([&](LayerVisit) { return ++seen < 7; }, [&](int) { ++boundaries; }) ||
        seen != 7 || boundaries != 1) return 1;
    if (!check_gguf_geometry()) {
        std::fprintf(stderr, "Inkling GGUF geometry normalization failed\n");
        return 1;
    }
    if (!check_shortconv_history()) {
        std::fprintf(stderr, "Inkling ShortConv commit or rollback history differs\n");
        return 1;
    }
    if (!check_depth_passes()) {
        std::fprintf(stderr, "Inkling pass depth state differs\n");
        return 1;
    }
    std::puts("Inkling layer traversal, pass depth state, GGUF geometry, and cache state tests passed");
}
