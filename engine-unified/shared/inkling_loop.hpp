#pragma once

#include <array>
#include <cstddef>
#include <limits>

namespace scream::inkling {

struct LayerVisit {
    int index;
    int layer;
    int pass;
    bool starts_pass = false;
};

struct LoopSchedule {
    int physical_layers;
    int core_begin;
    int core_end;
    int passes;

    constexpr int core_length() const noexcept { return core_end - core_begin; }

    constexpr bool valid() const noexcept {
        return physical_layers > 0 && 0 <= core_begin && core_begin <= core_end &&
               core_end <= physical_layers && passes > 0 &&
               (core_length() == 0 ? passes == 1
                : passes - 1 <= (std::numeric_limits<int>::max() - physical_layers) / core_length());
    }

    constexpr int visit_count() const noexcept {
        return physical_layers + (passes - 1) * core_length();
    }

    constexpr int coda_begin() const noexcept { return core_end + (passes - 1) * core_length(); }

    // Megla indexes the first visit by physical layer and appends the repeated core passes.
    constexpr int physical_first_slot(LayerVisit visit) const noexcept {
        return visit.pass == 0 ? visit.layer
            : physical_layers + (visit.pass - 1) * core_length() + (visit.layer - core_begin);
    }

    constexpr int layer_for_physical_first_slot(int slot) const noexcept {
        return slot < physical_layers ? slot : core_begin + (slot - physical_layers) % core_length();
    }

    // Strata's specialized CUDA path leaves a gap before the coda when fewer passes are run.
    constexpr int trained_slot(LayerVisit visit, const LoopSchedule& trained) const noexcept {
        return visit.layer < core_end ? visit.index : trained.coda_begin() + visit.layer - core_end;
    }

    constexpr bool uses_trained_slot(int slot, const LoopSchedule& trained) const noexcept {
        return slot >= 0 && slot < trained.visit_count() &&
               (slot < coda_begin() || slot >= trained.coda_begin());
    }

    constexpr bool fits_trained_slots(const LoopSchedule& trained) const noexcept {
        return valid() && physical_layers == trained.physical_layers && core_begin == trained.core_begin &&
               core_end == trained.core_end && passes <= trained.passes;
    }

    template<class Visit, class Begin>
    constexpr bool walk(Visit&& visit, Begin&& begin_pass) const {
        int index = 0;
        for (int layer = 0; layer < core_begin; ++layer) {
            if (!visit(LayerVisit{index++, layer, 0})) return false;
        }
        for (int pass = 0; pass < passes; ++pass) {
            begin_pass(pass);
            for (int layer = core_begin; layer < core_end; ++layer) {
                if (!visit(LayerVisit{index++, layer, pass, layer == core_begin})) return false;
            }
        }
        for (int layer = core_end; layer < physical_layers; ++layer) {
            if (!visit(LayerVisit{index++, layer, 0})) return false;
        }
        return true;
    }
};

struct LayerStep {
    int layer;
    int slot;
    bool repeated;
    bool starts_pass;
};

template <std::size_t Capacity>
struct LayerProgram {
    static_assert(Capacity > 0);
    std::array<LayerStep, Capacity> steps{};
    int count = 0;

    constexpr const LayerStep* begin() const noexcept { return steps.data(); }
    constexpr const LayerStep* end() const noexcept { return steps.data() + count; }
    constexpr const LayerStep& operator[](int index) const noexcept { return steps[index]; }

    template <typename Begin, typename Visit>
    constexpr void run(Begin&& begin_pass, Visit&& visit) const {
        for (const auto& step : *this) {
            if (step.starts_pass) begin_pass(step.repeated);
            visit(step);
        }
    }
};

// Cache placement is selected when building the program. Prefill and decode
// reuse the visits and loop boundaries without recalculating their slot IDs.
template <std::size_t Capacity, typename Slot>
constexpr LayerProgram<Capacity> compile_layer_program(const LoopSchedule& schedule, Slot slot_for) {
    LayerProgram<Capacity> program;
    if (!schedule.valid() || static_cast<std::size_t>(schedule.visit_count()) > Capacity) return program;
    schedule.walk([&](LayerVisit visit) {
        program.steps[program.count++] = {visit.layer, slot_for(visit), visit.pass > 0, visit.starts_pass};
        return true;
    }, [](int) {});
    return program;
}

template <typename Count>
struct DepthBankRange {
    Count begin;
    Count end;

    constexpr Count size() const noexcept { return end - begin; }
};

// The first core pass saves the prelude. Each repeated pass banks the prior
// core's residual blocks and output, then starts again from that prelude.
// The first core block is excluded because it starts from the prelude state.
template <typename Count>
class DepthPassState {
public:
    template <typename CapturePrelude, typename CaptureBank, typename RestorePrelude>
    constexpr void begin(bool repeated, Count blocks, CapturePrelude&& capture_prelude,
                         CaptureBank&& capture_bank, RestorePrelude&& restore_prelude) {
        if (!repeated) {
            prelude_blocks_ = blocks;
            capture_prelude(blocks);
            return;
        }
        const Count bank_begin = prelude_blocks_ < blocks ? prelude_blocks_ + 1 : blocks;
        capture_bank(DepthBankRange<Count>{bank_begin, blocks});
        restore_prelude(prelude_blocks_);
    }

private:
    Count prelude_blocks_ = 0;
};

// CPU and expert-parallel execution use host-owned rows for the same pass
// transition. CUDA graph paths supply their own storage and copy operations.
template <typename Rows, typename Blocks>
class HostDepthPass {
public:
    const Blocks& bank() const noexcept { return bank_; }
    const Rows& bank_output() const noexcept { return bank_output_; }

    void begin(bool repeated, Rows& current, Blocks& blocks) {
        state_.begin(repeated, blocks.size(), [&](auto) {
            prelude_ = current;
            prelude_blocks_ = blocks;
        }, [&](auto bank) {
            bank_.assign(blocks.begin() + static_cast<typename Blocks::difference_type>(bank.begin), blocks.end());
            bank_output_ = current;
        }, [&](auto) {
            current = prelude_;
            blocks = prelude_blocks_;
        });
    }

private:
    DepthPassState<typename Blocks::size_type> state_;
    Rows prelude_, bank_output_;
    Blocks prelude_blocks_, bank_;
};

inline constexpr LoopSchedule inkling2_mini{24, 6, 18, 3};

}  // namespace scream::inkling
