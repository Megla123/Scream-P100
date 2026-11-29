#include "../engine/core/command_scheduler.hpp"
#include "../engine/core/native_generation.hpp"
#include "../engine/core/prompt_cache.hpp"
#include "../engine/core/prefill.hpp"
#include "../engine/core/request_lifecycle.hpp"
#include "../engine/core/request_rows.hpp"
#include "../engine/core/worker_lifecycle.hpp"
#include "../shared/integer_list.hpp"
#include "../shared/speculative_window.hpp"

#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct WorkerFixture {
    std::vector<int>& events;
    int failure;

    ~WorkerFixture() { events.push_back(5); }

    int configure() {
        events.push_back(1);
        if (failure == 1) throw std::runtime_error("configure");
        return failure == 6 ? 6 : 0;
    }

    int load() {
        events.push_back(2);
        if (failure == 2) throw std::runtime_error("load");
        return 0;
    }

    int execute(scream::WorkerClock::time_point started) {
        events.push_back(3);
        if (failure == 3) throw std::runtime_error("execute");
        return started <= scream::WorkerClock::now() ? 0 : 1;
    }

    int on_error(scream::WorkerPhase phase, const std::exception& error) {
        events.push_back(4);
        switch (phase) {
            case scream::WorkerPhase::configure: return std::string_view(error.what()) == "configure" ? 11 : 1;
            case scream::WorkerPhase::load: return std::string_view(error.what()) == "load" ? 12 : 1;
            case scream::WorkerPhase::execute: return std::string_view(error.what()) == "execute" ? 13 : 1;
        }
        return 1;
    }
};

bool worker_lifetime() {
    std::vector<int> events;
    for (int failure = 0; failure <= 3; ++failure) {
        events.clear();
        const int status = scream::run_model_worker<WorkerFixture>(events, failure);
        std::vector<int> expected;
        for (int stage = 1; stage <= (failure == 0 ? 3 : failure); ++stage) expected.push_back(stage);
        if (failure != 0) expected.push_back(4);
        expected.push_back(5);
        if (events != expected || status != (failure == 0 ? 0 : 10 + failure)) return false;
    }
    events.clear();
    return scream::run_model_worker<WorkerFixture>(events, 6) == 6 && events == std::vector<int>{1, 5};
}

bool batch_row_layout() {
    const int owners[] = {7, 7, 2, 5, 5, 5}, counts[] = {2, 1, 3}, slots[] = {7, 2, 5};
    std::vector<scream::BatchRowSpan> packed;
    for (const auto span : scream::packed_batch_rows(owners, 6)) packed.push_back(span);
    if (packed.size() != 3) return false;
    int requests = 0;
    for (const auto span : scream::counted_batch_rows(counts, 3)) {
        if (span.owner != requests || packed[requests].owner != slots[requests] ||
            packed[requests].first != span.first || packed[requests].end() != span.end() ||
            span.count != counts[requests] || span.includes_prefix(0) ||
            !span.includes_prefix(1) || !span.includes_prefix(span.count) ||
            span.includes_prefix(span.count + 1)) return false;
        ++requests;
    }
    if (requests != 3 || packed.back().end() != 6) return false;
    for ([[maybe_unused]] auto span : scream::packed_batch_rows(nullptr, 0)) return false;
    for ([[maybe_unused]] auto span : scream::counted_batch_rows(nullptr, 0)) return false;
    return true;
}

bool speculative_prefix_commit() {
    using namespace scream;
    std::vector<int> visited;
    const auto verify = [&](int stop, int invalid) {
        visited.clear();
        return verify_speculative_prefix(4, [&](int row, bool has_draft) {
            visited.push_back(row);
            if (row == invalid) return VerifyRowAction::invalidate;
            if (row == stop || !has_draft) return VerifyRowAction::stop;
            return VerifyRowAction::proceed;
        });
    };
    int restored = -1, committed = 0;
    const auto restore = [&](int rows) { restored = rows; };
    const auto keep = [&] { ++committed; };
    const auto partial = verify(1, -1);
    if (!partial.valid || partial.last_row() != 1 || partial.discarded() != 2 ||
        visited != std::vector<int>{0, 1}) return false;
    partial.settle(restore, keep);
    if (restored != 2 || committed != 0) return false;
    const auto complete = verify(-1, -1);
    if (!complete.valid || complete.last_row() != 3 || complete.discarded() != 0 ||
        visited != std::vector<int>{0, 1, 2, 3}) return false;
    complete.settle(restore, keep);
    const auto corrupt = verify(-1, 3);
    if (corrupt.valid || corrupt.kept != 0 || visited != std::vector<int>{0, 1, 2, 3}) return false;
    corrupt.settle(restore, keep);
    return restored == 2 && committed == 1;
}

bool decode_window_planning() {
    using namespace scream;
    const std::vector<int> widths{3, 0, 2, 2, 1};
    std::vector<int> visit;
    const auto width = [&](int slot) { return widths[slot]; };
    const auto append = [&](BatchRowSpan span) {
        visit.insert(visit.end(), {span.owner, span.first, span.count});
        return true;
    };
    const auto first = plan_decode_window(5, 3, 5, width, append);
    if (!first.valid || first.rows != 3 || first.slots != 2 || first.next_slot != 0 ||
        visit != std::vector<int>{3, 0, 2, 4, 2, 1}) return false;
    visit.clear();
    const auto next = plan_decode_window(5, first.next_slot, 5, width, append);
    if (!next.valid || next.rows != 5 || next.slots != 2 || next.next_slot != 3 ||
        visit != std::vector<int>{0, 0, 3, 2, 3, 2}) return false;
    const auto reject = plan_decode_window(5, 4, 10, width, [](BatchRowSpan span) { return span.owner != 0; });
    if (reject.valid || reject.rows != 1 || reject.slots != 1 || reject.next_slot != 0) return false;
    const auto empty = plan_decode_window(0, 0, 0, width, append);
    if (!empty.valid || empty.rows != 0 || empty.slots != 0 || empty.next_slot != 0) return false;

    return balanced_spare_rows(5, 3, 0) == 2 && balanced_spare_rows(5, 3, 2) == 1 &&
           balanced_spare_rows(5, 0, 0) == 0 && mixed_prefill_budget(64, 2, 8) == 8 &&
           mixed_prefill_budget(64, 0, 8) == 64 && mixed_prefill_budget(64, 2, 0) == 62 &&
           mixed_prefill_share(5, 2) == 2 && mixed_prefill_share(2, 4) == 1 &&
           mixed_prefill_share(0, 4) == 0 && mixed_prefill_share(5, 0) == 0;
}

bool native_generation_fields() {
    using namespace scream;
    const auto bare = native_command("GEN");
    const auto separated = native_command("GEN ");
    if (bare.arguments || !separated.arguments || !separated.arguments->empty()) return false;
    if (generation_command("GENI").kind != GenerationKind::single || !generation_command("GENI").embeddings ||
        generation_command("BGENI").kind != GenerationKind::batch || !generation_command("BGENI").embeddings ||
        generation_command("GENERATE").kind != GenerationKind::named || generation_command("GENERATE").embeddings ||
        generation_command("gen").kind != GenerationKind::unknown ||
        generation_command(native_command("GEN\t7 2").name).kind != GenerationKind::unknown) return false;

    const std::string line = "BGENI  3 20 temperature=0.7 meta=a=b path%20x=3 5,7,13  ";
    const auto command = native_command(line);
    NativeArguments<> inkling(*command.arguments);
    if (inkling.next() != "3" || inkling.next() != "20" || inkling.last() != "5,7,13" ||
        inkling.last() != "path%20x=3") return false;
    const auto first = inkling.next_option(), second = inkling.next_option();
    if (!first || first->key != "temperature" || first->value != "0.7" || !second ||
        second->key != "meta" || second->value != "a=b" || inkling.next_option() || !inkling.last().empty()) return false;

    NativeArguments<NativeDelimiter::ascii_whitespace> split("\t 32\tckpt=1\r\n\v42,43\f ");
    if (split.next() != "32" || split.next() != "ckpt=1" || split.last() != "42,43" || !split.next().empty()) return false;
    NativeArguments<> layer(" ckpt=   11, 12,13");
    const auto empty_value = layer.next_option();
    if (!empty_value || empty_value->key != "ckpt" || !empty_value->value.empty() ||
        layer.next_option() || layer.remaining() != "11, 12,13") return false;

    std::string long_prompt = "seed=123 ";
    for (int i = 0; i < 200000; ++i) long_prompt += "27,";
    long_prompt += '9';
    NativeArguments<> long_request(long_prompt);
    if (!long_request.next_option() || long_request.next_option()) return false;
    const auto prompt = long_request.remaining();
    return prompt.data() == long_prompt.data() + 9 && prompt.size() == 600001 && prompt.back() == '9';
}

bool checkpoint_selection() {
    using namespace scream;
    const std::vector<int64_t> prompt{11, 12, 13, 14};
    const std::vector<int32_t> cached{11, 12, 13};
    if (complete_cached_prefix(prompt, cached) != 3 ||
        common_token_prefix(prompt, std::vector<int32_t>{11, 0, 13}, prompt.size()) != 1 ||
        complete_cached_prefix(prompt, std::vector<int32_t>{11, 12, 13, 14}) != 0) return false;

    struct Checkpoint { std::size_t rows; bool eligible; };
    const std::vector<Checkpoint> checkpoints{{0, true}, {4, true}, {5, false}, {4, true}, {10, false}};
    const auto count = [](const Checkpoint& c) { return c.rows; };
    const auto eligible = [](const Checkpoint& c, std::size_t) { return c.eligible; };
    const auto older = select_cached_checkpoint(checkpoints, 3, count, eligible);
    const auto newer = select_cached_checkpoint<CheckpointTie::last>(checkpoints, 3, count, eligible);
    const auto live = select_cached_checkpoint(checkpoints, 4, count, eligible);
    if (older.rows != 4 || older.checkpoint != 1 || newer.rows != 4 || newer.checkpoint != 3 ||
        live.rows != 4 || live.checkpoint) return false;

    const auto prefix = [](std::size_t rows) { return PrefixReuse{rows, rows, std::nullopt}; };
    const std::vector<std::size_t> parked{8, 3, 8};
    const auto forward = choose_parked_prefix(parked, 4, prefix);
    const auto reverse = choose_parked_prefix<ParkedOrder::reverse>(parked, 4, prefix);
    if (!forward || !reverse || forward->index != 0 || reverse->index != 2 ||
        choose_parked_prefix<ParkedOrder::reverse>(parked, 8, prefix)) return false;

    using Image = std::pair<int, unsigned>;
    const std::vector<Image> images{{1, 10}, {7, 20}, {2, 30}};
    const auto below = [](const Image& image) { return image.first < 4; };
    return prefix_records_match(images, std::vector<Image>{{1, 10}, {2, 30}}, below) &&
           !prefix_records_match(images, std::vector<Image>{{2, 30}, {1, 10}}, below) &&
           !prefix_records_match(images, std::vector<Image>{{1, 10}}, below) &&
           !prefix_records_match(images, images, below);
}

}  // namespace

int main() {
    if (!batch_row_layout()) {
        std::fputs("Packed and counted request row layouts differ\n", stderr);
        return 1;
    }
    if (!decode_window_planning()) {
        std::fputs("Batch decode window planning differs\n", stderr);
        return 1;
    }
    if (!speculative_prefix_commit()) {
        std::fputs("Speculative prefix commit or invalidation differs\n", stderr);
        return 1;
    }
    if (!worker_lifetime()) {
        std::fputs("Worker loading, execution, and cleanup ran out of order\n", stderr);
        return 1;
    }
    if (!native_generation_fields()) {
        std::fputs("Native generation command fields differ\n", stderr);
        return 1;
    }
    if (!checkpoint_selection()) {
        std::fputs("Cached checkpoint selection or image identity differs\n", stderr);
        return 1;
    }
    using scream::IntegerListError;
    using scream::IntegerListFormat;
    std::vector<int> ids;
    auto csv = [&](std::string_view input) {
        return scream::read_integer_list<IntegerListFormat::csv>(input, ids, 0, 248063);
    };
    if (csv("3, +4,\t-0").error != IntegerListError::none || ids != std::vector<int>{3, 4, 0}) return 1;
    const auto range = csv("1,248064");
    if (range.error != IntegerListError::range || range.field != "248064" || !ids.empty()) return 1;
    const auto malformed = csv("3,2e4");
    if (malformed.error != IntegerListError::invalid || malformed.field != "2e4" ||
        csv("3,,4").error != IntegerListError::invalid ||
        csv("3,").error != IntegerListError::invalid ||
        csv("9999999999999999999999").error != IntegerListError::invalid ||
        csv(" \t").error != IntegerListError::empty) return 1;
    auto compact = [&](std::string_view input) {
        return scream::read_integer_list<IntegerListFormat::compact>(input, ids);
    };
    if (compact("1+2,\t-3,").error != IntegerListError::none || ids != std::vector<int>{1, 2, -3} ||
        compact("1\t,2").error != IntegerListError::invalid ||
        compact("2147483648").error != IntegerListError::range) return 1;
    std::vector<int64_t> wide_ids;
    auto spaced = [&](std::string_view input) {
        return scream::read_integer_list<IntegerListFormat::comma_or_space>(input, wide_ids, 0, INT32_MAX);
    };
    if (spaced(" ,\t0 , ,1 \n2147483647 ").error != IntegerListError::none ||
        wide_ids != std::vector<int64_t>{0, 1, INT32_MAX} ||
        spaced("1 +2").error != IntegerListError::invalid ||
        spaced("-1").error != IntegerListError::range) return 1;

    using scream::AdmissionError;
    using scream::ContextBudget;
    using scream::plan_request;
    const auto fits = plan_request(4, 4, 16, 8, ContextBudget::reserve_output);
    const auto final_prediction = plan_request(16, INT64_MAX, 16, 0, ContextBudget::clip_output);
    const auto prefill_only = plan_request(16, 0, 16, 0, ContextBudget::clip_output);
    const auto clip = plan_request(13, INT64_MAX, 16, 0, ContextBudget::clip_output);
    const auto prompt_only = plan_request(15, INT64_MAX, 16, 1, ContextBudget::check_prompt);
    if (!fits || fits.prompt_rows != 4 || fits.max_new != 4 ||
        plan_request(4, 5, 16, 8, ContextBudget::reserve_output).error != AdmissionError::context_limit ||
        !plan_request(8, 0, 16, 8, ContextBudget::reserve_output) ||
        !final_prediction || final_prediction.prompt_rows != 16 || final_prediction.max_new != 1 ||
        !prefill_only || prefill_only.max_new != 0 || !clip || clip.max_new != 3 ||
        !prompt_only || prompt_only.max_new != INT64_MAX ||
        plan_request(16, 0, 16, 1, ContextBudget::check_prompt).error != AdmissionError::context_limit ||
        plan_request(UINT64_MAX, 0, INT64_MAX, 8, ContextBudget::reserve_output).error != AdmissionError::context_limit ||
        plan_request(1, 0, 8, 8, ContextBudget::reserve_output).error != AdmissionError::context_limit ||
        plan_request(1, 0, INT64_MAX, -1, ContextBudget::check_prompt).error != AdmissionError::context_limit ||
        plan_request(1, -1, 16, 0, ContextBudget::clip_output).error != AdmissionError::negative_output ||
        plan_request(0, 0, 16, 0, ContextBudget::check_prompt).error != AdmissionError::empty_prompt) {
        std::fputs("Request context admission changed\n", stderr);
        return 1;
    }

    using scream::Finish;
    const auto is_loop = [] { return true; };
    if (scream::finish_after_token(true, true, true, true, is_loop) != Finish::stop ||
        scream::finish_after_token(false, true, true, false, is_loop) != Finish::hold ||
        scream::finish_after_token(false, true, false, true, is_loop) != Finish::loop ||
        scream::finish_after_token(false, true, false, false, is_loop) != Finish::length ||
        scream::finish_after_token(false, false, false, false, is_loop) != Finish::loop ||
        scream::finish_after_token(false, false, false, true, [] { return false; }) != Finish::running) {
        std::fputs("Generation finish reason priority changed\n", stderr);
        return 1;
    }
    if (std::string_view(scream::finish_name(Finish::cancel)) != "cancel" || scream::finish_name(Finish::running)) return 1;
    if (scream::finish_batched_token(true, true, true, is_loop, true) != Finish::stop ||
        scream::finish_batched_token(false, true, true, is_loop, true) != Finish::cancel ||
        scream::finish_batched_token(false, false, true, is_loop, true) != Finish::length ||
        scream::finish_batched_token(false, false, false, is_loop, true) != Finish::hold ||
        scream::finish_batched_token(false, false, false, [] { return false; }, true) != Finish::length) return 1;

    scream::OutputBudget budget{3, 1};
    if (budget.remaining() != 2 || budget.exhausted()) return 1;
    budget.record();
    budget.record();
    if (budget.emitted != 3 || !budget.exhausted() ||
        scream::finish_after_token(true, budget.exhausted()) != Finish::stop) return 1;

    scream::RequestState request;
    request.cancel();
    if (request.active() || request.cancelled()) return 1;
    request.admit(6);
    if (!request.prefilling() || request.decoding() || request.output.remaining() != 6) return 1;
    request.start_decode();
    request.output.record();
    request.pause();
    if (!request.active() || !request.paused() || request.decoding() || request.output.emitted != 1) return 1;
    request.start_decode();
    request.cancel();
    if (!request.decoding() || !request.cancelled()) return 1;
    request.release();
    if (request.active() || request.cancelled()) return 1;
    request.admit(2);
    if (!request.prefilling() || request.output.emitted || request.output.limit != 2) return 1;
    scream::BasicRequestState<int64_t> wide_request;
    wide_request.admit(INT64_C(1) << 40);
    wide_request.output.record();
    if (wide_request.output.remaining() != (INT64_C(1) << 40) - 1) return 1;
    scream::RequestState decoding;
    decoding.admit(3);
    const auto filled = scream::decode_request(decoding, [&] {
        if (!decoding.decoding()) return Finish::nonfinite;
        decoding.output.record();
        return Finish::running;
    });
    if (filled.failed || filled.finish != Finish::length || decoding.output.emitted != 3) return 1;
    decoding.admit(2);
    const auto interrupted = scream::decode_request(decoding, [] { return Finish::cancel; });
    if (interrupted.failed || interrupted.finish != Finish::cancel || decoding.output.emitted != 0) return 1;
    const auto failed_decode = scream::decode_request(decoding, [] { return scream::DecodeResult::failure(); });
    if (!failed_decode.failed || decoding.output.emitted != 0) return 1;
    const auto extended = scream::decode_request(decoding, [&] {
        decoding.output.record();
        if (decoding.output.emitted == 2) decoding.output.limit = 4;
        return Finish::running;
    });
    if (extended.failed || extended.finish != Finish::length || decoding.output.emitted != 4) return 1;

    const int verified[] = {19, 4, 7, 3};
    std::vector<int> emitted;
    const auto first = scream::emit_verified_window(request.output, verified, 4,
        [&](int, int token) { emitted.push_back(token); }, [&](int rows, int token) {
            return scream::finish_after_token(token == 4 && rows == 2, request.output.exhausted());
        });
    if (first.rows != 2 || first.finish != Finish::stop || emitted != std::vector<int>{19, 4}) return 1;
    const auto second = scream::emit_verified_window(request.output, verified + 2, 2,
        [&](int, int token) { emitted.push_back(token); }, [](int, int) { return Finish::stop; });
    if (second.rows || second.finish != Finish::length || emitted.size() != 2) return 1;
    request.admit(4);
    const auto held = scream::emit_verified_window(request.output, verified, 4,
        [&](int, int token) { emitted.push_back(token); }, [](int rows, int) {
            return rows == 2 ? Finish::hold : Finish::running;
        });
    if (held.rows != 2 || held.finish != Finish::hold || request.output.remaining() != 2) return 1;
    wide_request.admit(1);
    const auto released_hold = scream::emit_verified_window(wide_request.output, verified, 4,
        [&](int, int token) { if (token == 19) wide_request.output.limit = 3; },
        [](int, int) { return Finish::running; });
    if (released_hold.rows != 3 || released_hold.finish != Finish::length || !wide_request.output.exhausted()) return 1;
    const int targets[] = {4, 7, 5, 6};
    if (scream::matched_draft_prefix(verified, targets, 4) != 2 ||
        scream::matched_draft_prefix(verified, targets, 2) != 1 ||
        scream::matched_draft_prefix(verified, targets, 1) != 0 ||
        scream::matched_draft_prefix(verified, targets + 1, 3) != 0) return 1;

    std::vector<int> checked_drafts;
    if (scream::matched_draft_prefix(verified, targets, 4, [&](int row) {
            checked_drafts.push_back(row);
            return row < 2;
        }) != 1 || checked_drafts != std::vector<int>{1, 2}) return 1;

    using scream::CommandIntake;
    using scream::CommandDispatch;
    using scream::CommandRead;
    using scream::ScheduleAction;
    std::vector<bool> waited;
    int commands = 0;
    auto receive = [&](bool wait) {
        waited.push_back(wait);
        return commands < 2 ? CommandRead::message : CommandRead::empty;
    };
    auto dispatch = [&] { ++commands; return CommandDispatch::accepted; };
    if (scream::schedule_commands(false, true, CommandIntake::single, receive, dispatch) != ScheduleAction::handled ||
        waited != std::vector<bool>{true} || commands != 1) return 1;
    if (scream::schedule_commands(true, true, CommandIntake::drain, receive, dispatch) != ScheduleAction::compute ||
        waited != std::vector<bool>{true, false, false} || commands != 2) return 1;
    if (scream::schedule_commands(true, false, CommandIntake::drain, receive, dispatch) != ScheduleAction::compute ||
        scream::schedule_commands(false, false, CommandIntake::drain, receive, dispatch) != ScheduleAction::shutdown ||
        waited.size() != 3 || commands != 2) return 1;
    if (scream::schedule_commands(false, true, CommandIntake::drain, [](bool) { return CommandRead::closed; },
                                  dispatch) != ScheduleAction::shutdown || commands != 2) return 1;
    auto pending = [](bool) { return CommandRead::message; };
    if (scream::schedule_commands(true, true, CommandIntake::single, pending, [] { return CommandDispatch::stopped; }) !=
            ScheduleAction::shutdown ||
        scream::schedule_commands(true, true, CommandIntake::single, pending, [] { return CommandDispatch::failed; }) !=
            ScheduleAction::failure ||
        scream::schedule_commands(true, true, CommandIntake::drain, pending, [] { return CommandDispatch::yield; }) !=
            ScheduleAction::compute) return 1;
    int ticks = 0;
    bool has_work = false;
    const int failed = scream::run_native_scheduler(CommandIntake::single, [&] {
        return scream::SchedulerStatus{has_work, true};
    }, [&](bool wait) {
        waited.push_back(wait);
        return has_work ? CommandRead::empty : CommandRead::message;
    }, [&] {
        has_work = true;
        return CommandDispatch::accepted;
    }, [&] {
        ++ticks;
        return scream::ComputeStep::failed;
    });
    if (failed != 1 || ticks != 1 || waited.size() != 5 || !waited[3] || waited[4]) return 1;
    int reads = 0;
    int ready_checks = 0;
    const int yielded = scream::run_native_scheduler(CommandIntake::single, [&] {
        ++ready_checks;
        return scream::SchedulerStatus{false, true};
    }, [&](bool wait) {
        ++reads;
        return wait ? CommandRead::message : CommandRead::closed;
    }, [] { return CommandDispatch::yield; }, [&] {
        return reads == 1 && ready_checks == 1 ? scream::ComputeStep::stopped : scream::ComputeStep::failed;
    });
    if (yielded != 0 || reads != 1 || ready_checks != 1) return 1;

    const std::vector<int> prompt{3, 7, 12, 2};
    const std::vector<int> live{3, 7, 11, 2, 4};
    const std::vector<int> checkpoint{3, 7, 12};
    if (scream::common_token_prefix(prompt, live, prompt.size()) != 2 ||
        scream::common_token_prefix(prompt, checkpoint, 1) != 1 ||
        scream::common_token_prefix(prompt, checkpoint, 0) != 0 ||
        scream::complete_cached_prefix(prompt, checkpoint) != checkpoint.size() ||
        scream::complete_cached_prefix(prompt, live) != 0 ||
        scream::complete_cached_prefix(prompt, prompt) != 0 ||
        !scream::is_token_prefix(prompt, prompt) || scream::is_token_prefix(prompt, live) ||
        scream::complete_cached_prefix(prompt, std::vector<int>{3, 8}) != 0) {
        std::fputs("Cache prefix selection no longer preserves the pending input token\n", stderr);
        return 1;
    }
    const std::vector<std::size_t> checkpoints{2, 3, 3, 5};
    const auto rows_of = [](std::size_t rows) { return rows; };
    using scream::ResumePolicy;
    const auto full = scream::reuse_cached_prefix(4, 4, 5, checkpoints, rows_of, ResumePolicy::full_sequence);
    const auto rollback = scream::reuse_cached_prefix(4, 4, 3, checkpoints, rows_of, ResumePolicy::full_sequence);
    if (full.rows != 4 || full.checkpoint || rollback.rows != 3 || rollback.checkpoint != 2) return 1;
    const std::vector<std::size_t> matches{3, 5, 5, 1};
    const auto parked = scream::choose_parked_prefix(matches, 3, [&](std::size_t matched) {
        return scream::reuse_cached_prefix(matched, 6, 5, checkpoints, rows_of, ResumePolicy::checkpoint);
    });
    if (!parked || parked->index != 1 || parked->reuse.rows != 5 || parked->reuse.checkpoint != 3) return 1;
    if (scream::choose_parked_prefix(matches, 5, [&](std::size_t matched) {
        return scream::reuse_cached_prefix(matched, 6, 5, checkpoints, rows_of, ResumePolicy::checkpoint);
    })) return 1;
    auto span = scream::prefill_span(3, 19, 10);
    span.stop_at(3);
    span.stop_at(9);
    span.stop_at(19);
    if (span.begin != 3 || span.end != 9 || span.size() != 6) return 1;

    const std::vector<int> cuts{2, 5, 5, 8, 10};
    std::vector<std::pair<int, int>> feeds;
    std::vector<int> saved;
    using scream::PrefillSpan;
    using scream::prepare_prefill_chunks;
    auto remember_chunk = [&](int chunk, PrefillSpan<int> rows) {
        if (chunk != static_cast<int>(feeds.size())) return false;
        feeds.emplace_back(rows.begin, rows.end);
        return true;
    };
    const auto tail = prepare_prefill_chunks(PrefillSpan<int>{4, 13}, 4, 3, 2, remember_chunk);
    if (tail.begin != 4 || tail.end != 12 || feeds != std::vector<std::pair<int, int>>{{4, 8}, {8, 12}})
        return 1;
    feeds.clear();
    const auto partial = prepare_prefill_chunks(PrefillSpan<int>{4, 13}, 4, 3, 0,
        [&](int chunk, PrefillSpan<int> rows) { return chunk == 0 && remember_chunk(chunk, rows); });
    if (partial.end != 8 || feeds != std::vector<std::pair<int, int>>{{4, 8}}) return 1;
    feeds.clear();
    const auto restart = prepare_prefill_chunks(PrefillSpan<int>{partial.end, 13}, 4, 2, 0, remember_chunk);
    if (restart.end != 13 || feeds != std::vector<std::pair<int, int>>{{8, 12}, {12, 13}}) return 1;
    feeds.clear();
    const auto forced = prepare_prefill_chunks(PrefillSpan<int>{12, 13}, 4, 3, 2, remember_chunk);
    if (forced.end != 13 || feeds != std::vector<std::pair<int, int>>{{12, 13}}) return 1;
    const auto wide = prepare_prefill_chunks(PrefillSpan<uint64_t>{UINT64_MAX - 9, UINT64_MAX},
        uint64_t{4}, 3, uint64_t{0}, [](int, PrefillSpan<uint64_t>) { return true; });
    if (wide.size() != 9 || wide.end != UINT64_MAX) return 1;
    feeds.clear();
    scream::prefill_with_checkpoints(3, 10, cuts,
        [&](scream::PrefillSpan<int> range) { feeds.emplace_back(range.begin, range.end); },
        [&](int cut) { saved.push_back(cut); });
    if (feeds != std::vector<std::pair<int, int>>{{3, 5}, {5, 8}, {8, 10}} ||
        saved != std::vector<int>{5, 8}) return 1;

    struct Interrupted {};
    saved.clear();
    try {
        scream::prefill_with_checkpoints(3, 10, cuts, [](scream::PrefillSpan<int> range) {
            if (range.end == 8) throw Interrupted{};
        }, [&](int cut) { saved.push_back(cut); });
        return 1;
    } catch (const Interrupted&) {
        if (saved != std::vector<int>{5}) return 1;
    }

    using scream::PrefillResult;
    const auto complete = [](scream::PrefillSpan<int>) { return PrefillResult::complete; };
    const auto keep = [&](int cut) {
        saved.push_back(cut);
        return PrefillResult::complete;
    };
    saved.clear();
    if (scream::run_prefill(3, 10, cuts, complete, keep) != PrefillResult::complete ||
        saved != std::vector<int>{5, 8, 10}) return 1;

    saved.clear();
    if (scream::run_prefill(3, 10, cuts, [](scream::PrefillSpan<int> range) {
            return range.end == 8 ? PrefillResult::stopped : PrefillResult::complete;
        }, keep) != PrefillResult::stopped || saved != std::vector<int>{5}) return 1;

    feeds.clear();
    if (scream::run_prefill(3, 10, cuts, [&](scream::PrefillSpan<int> range) {
            feeds.emplace_back(range.begin, range.end);
            return PrefillResult::complete;
        }, [](int) { return PrefillResult::failed; }) != PrefillResult::failed ||
        feeds != std::vector<std::pair<int, int>>{{3, 5}}) return 1;
    std::puts("Shared request state, finish reasons, cache reuse, and prefill spans passed");
}
