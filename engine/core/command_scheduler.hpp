#pragma once

namespace scream {

enum class CommandRead { empty, message, closed };
enum class CommandIntake { single, drain };
enum class CommandDispatch { accepted, yield, stopped, failed };
enum class ScheduleAction { compute, handled, shutdown, failure };
enum class ComputeStep { again, stopped, failed };

struct SchedulerStatus {
    bool has_work;
    bool accepting;
};

// Idle workers can wait for input. Workers with runnable requests poll first
// and execute a model step when their command policy has finished admitting work.
// A command can also yield directly to compute for a newly prepared request.
template <typename Receive, typename Dispatch>
ScheduleAction schedule_commands(bool has_work, bool accepting, CommandIntake intake,
                                 Receive&& receive, Dispatch&& dispatch) {
    if (!accepting) return has_work ? ScheduleAction::compute : ScheduleAction::shutdown;
    const CommandRead read = receive(!has_work);
    if (read == CommandRead::closed) return ScheduleAction::shutdown;
    if (read == CommandRead::empty) return ScheduleAction::compute;

    do {
        const auto result = dispatch();
        if (result == CommandDispatch::failed) return ScheduleAction::failure;
        if (result == CommandDispatch::stopped) return ScheduleAction::shutdown;
        if (result == CommandDispatch::yield) return ScheduleAction::compute;
        if (intake == CommandIntake::single) return ScheduleAction::handled;
    } while (receive(false) == CommandRead::message);
    return ScheduleAction::compute;
}

template <typename Ready, typename Receive, typename Dispatch, typename Compute>
int run_native_scheduler(CommandIntake intake, Ready&& ready, Receive&& receive,
                         Dispatch&& dispatch, Compute&& compute) {
    for (;;) {
        const SchedulerStatus status = ready();
        const auto action = schedule_commands(status.has_work, status.accepting, intake, receive, dispatch);
        if (action == ScheduleAction::shutdown) return 0;
        if (action == ScheduleAction::failure) return 1;
        if (action == ScheduleAction::handled) continue;
        switch (compute()) {
            case ComputeStep::again: break;
            case ComputeStep::stopped: return 0;
            case ComputeStep::failed: return 1;
        }
    }
}

}  // namespace scream
