#pragma once

#include <algorithm>
#include <cstdint>

namespace scream {

enum class ContextBudget { reserve_output, clip_output, check_prompt };
enum class AdmissionError { none, empty_prompt, negative_output, context_limit };

struct RequestAdmission {
    std::int64_t prompt_rows = 0;
    std::int64_t max_new = 0;
    AdmissionError error = AdmissionError::empty_prompt;

    constexpr explicit operator bool() const noexcept { return error == AdmissionError::none; }
};

// The transport supplies its reserved positions and output budget policy.
// Subtract from the context before narrowing the prompt size or adding row counts.
constexpr RequestAdmission plan_request(std::uint64_t prompt_rows, std::int64_t max_new,
                                        std::int64_t context, std::int64_t reserved,
                                        ContextBudget policy) noexcept {
    if (prompt_rows == 0) return {0, 0, AdmissionError::empty_prompt};
    if (max_new < 0) return {0, 0, AdmissionError::negative_output};
    if (reserved < 0 || context <= reserved || prompt_rows > static_cast<std::uint64_t>(context - reserved))
        return {0, 0, AdmissionError::context_limit};

    const auto prompt = static_cast<std::int64_t>(prompt_rows);
    const auto available = context - reserved - prompt;
    if (policy == ContextBudget::reserve_output && max_new > available)
        return {0, 0, AdmissionError::context_limit};
    // Megla can emit the last prompt row's prediction when all KV positions are used.
    if (policy == ContextBudget::clip_output) max_new = std::min(max_new, std::max<std::int64_t>(1, available));
    return {prompt, max_new, AdmissionError::none};
}

enum class Finish { running, stop, length, cancel, hold, loop, nonfinite };

constexpr const char* finish_name(Finish finish) noexcept {
    switch (finish) {
        case Finish::running: return nullptr;
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
        case Finish::hold: return "hold";
        case Finish::loop: return "loop";
        case Finish::nonfinite: return "nonfinite";
    }
    return "?";
}

// The token that ends the request is counted. Cache position and admission
// are managed separately because a backend can keep its next token pending.
template <typename Count>
struct BasicOutputBudget {
    Count limit = 0;
    Count emitted = 0;

    constexpr Count remaining() const noexcept { return limit - emitted; }
    constexpr bool exhausted() const noexcept { return emitted >= limit; }
    constexpr void record() noexcept { ++emitted; }
};

enum class RequestPhase { idle, prefill, decode, paused };

template <typename Count>
class BasicRequestState {
public:
    BasicOutputBudget<Count> output;

    constexpr bool active() const noexcept { return phase_ != RequestPhase::idle; }
    constexpr bool prefilling() const noexcept { return phase_ == RequestPhase::prefill; }
    constexpr bool decoding() const noexcept { return phase_ == RequestPhase::decode; }
    constexpr bool paused() const noexcept { return phase_ == RequestPhase::paused; }
    constexpr bool cancelled() const noexcept { return cancelled_; }

    constexpr void admit(Count limit) noexcept {
        output = {limit};
        phase_ = RequestPhase::prefill;
        cancelled_ = false;
    }
    constexpr void start_decode() noexcept { phase_ = RequestPhase::decode; }
    constexpr void pause() noexcept { phase_ = RequestPhase::paused; }
    constexpr void cancel() noexcept { cancelled_ = active(); }
    constexpr void release() noexcept {
        phase_ = RequestPhase::idle;
        cancelled_ = false;
    }

private:
    RequestPhase phase_ = RequestPhase::idle;
    bool cancelled_ = false;
};

using OutputBudget = BasicOutputBudget<int>;
using RequestState = BasicRequestState<int>;

struct DecodeResult {
    Finish finish;
    bool failed = false;

    static constexpr DecodeResult failure() noexcept { return {Finish::running, true}; }
};

template <typename Count, typename DecodeStep>
DecodeResult decode_request(BasicRequestState<Count>& request, DecodeStep&& step) {
    request.start_decode();
    while (!request.output.exhausted()) {
        const DecodeResult result{step()};
        if (result.failed || result.finish != Finish::running) return result;
    }
    return {Finish::length};
}

// Extended Strata commands give the repetition guard priority over the token
// limit. Interactive and batch commands give the reasoning hold priority.
template <typename Repeated>
Finish finish_after_token(bool stop, bool length, bool hold, bool early_loop, Repeated&& repeated) {
    if (stop) return Finish::stop;
    if (early_loop && repeated()) return Finish::loop;
    if (hold) return Finish::hold;
    if (length) return Finish::length;
    if (!early_loop && repeated()) return Finish::loop;
    return Finish::running;
}

constexpr Finish finish_after_token(bool stop, bool length) noexcept {
    return stop ? Finish::stop : length ? Finish::length : Finish::running;
}

// Strata's layer backend prioritizes STOP and the output budget before its
// reasoning hold. A context limit is checked after the hold.
template <typename Hold>
Finish finish_batched_token(bool stop, bool cancelled, bool exhausted, Hold&& hold, bool context_limit) {
    if (stop) return Finish::stop;
    if (cancelled) return Finish::cancel;
    if (exhausted) return Finish::length;
    if (hold()) return Finish::hold;
    return context_limit ? Finish::length : Finish::running;
}

struct EmittedWindow {
    int rows = 0;
    Finish finish = Finish::running;
};

// Return the rows whose tokens reached the output. A backend uses that count
// when committing KV or rolling back the remainder of a speculative window.
template <typename Count, typename Token, typename Emit, typename CheckFinish>
EmittedWindow emit_verified_window(BasicOutputBudget<Count>& output, const Token* tokens, int available,
                                   Emit&& emit, CheckFinish&& check_finish) {
    EmittedWindow result;
    if (output.exhausted()) return {0, Finish::length};
    for (int i = 0; i < available; ++i) {
        const Token token = tokens[i];
        ++result.rows;
        output.record();
        emit(i, token);
        result.finish = check_finish(result.rows, token);
        if (result.finish == Finish::running && output.exhausted()) result.finish = Finish::length;
        if (result.finish != Finish::running) break;
    }
    return result;
}

}  // namespace scream
