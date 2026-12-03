#pragma once

#include <chrono>
#include <exception>
#include <utility>

namespace scream {

enum class WorkerPhase { configure, load, execute };
using WorkerClock = std::chrono::steady_clock;

class ModelWorkerRun {
public:
    WorkerPhase phase() const noexcept { return phase_; }

    WorkerClock::time_point begin_loading() noexcept {
        phase_ = WorkerPhase::load;
        return WorkerClock::now();
    }

    void begin_execution() noexcept { phase_ = WorkerPhase::execute; }

private:
    WorkerPhase phase_ = WorkerPhase::configure;
};

// A layer-split worker can keep its compiled sessions in the loading stack
// frame. The same lifecycle also drives model state held in a worker object.
template <typename Startup, typename OnError>
int run_worker_scope(Startup startup, OnError on_error) {
    ModelWorkerRun run;
    try {
        return startup(run);
    } catch (const std::exception& error) {
        return on_error(run.phase(), error);
    }
}

// Keep the model instance alive through the error handler. Workers that can
// unwind release the reader, sessions, and weights when this scope ends.
// The split worker can still exit immediately on a fatal device failure.
template <typename Worker, typename... Options>
int run_model_worker(Options&&... options) {
    Worker worker{std::forward<Options>(options)...};
    return run_worker_scope([&](ModelWorkerRun& run) {
        if (const int status = worker.configure(); status != 0) return status;
        const auto started = run.begin_loading();
        if (const int status = worker.load(); status != 0) return status;
        run.begin_execution();
        return worker.execute(started);
    }, [&](WorkerPhase phase, const std::exception& error) { return worker.on_error(phase, error); });
}

}  // namespace scream
