#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <utility>

namespace scream {

template <typename Command>
class CommandInbox {
public:
    void push(Command&& command) {
        std::lock_guard<std::mutex> lock(mutex_);
        commands_.push_back(std::move(command));
        changed_.notify_one();
    }

    // Build a tagged command under the same lock that orders it in the inbox.
    template <typename MakeCommand>
    void enqueue(MakeCommand make_command) {
        std::lock_guard<std::mutex> lock(mutex_);
        commands_.push_back(make_command());
        changed_.notify_one();
    }

    template <typename Update>
    void synchronize(Update update) {
        std::lock_guard<std::mutex> lock(mutex_);
        update();
    }

    template <typename Update>
    void publish(Update update) {
        synchronize(update);
        changed_.notify_all();
    }

    void close() { publish([&] { closed_ = true; }); }

    bool drained() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_ && commands_.empty();
    }

    bool next(Command& command, bool wait, std::chrono::milliseconds limit = std::chrono::milliseconds::max()) {
        return take(wait, limit, [&](Command&& next) { command = std::move(next); });
    }

    template <typename Consume>
    bool take(bool wait, std::chrono::milliseconds limit, Consume consume) {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto ready = [&] { return closed_ || !commands_.empty(); };
        if (wait && limit == std::chrono::milliseconds::max()) changed_.wait(lock, ready);
        else if (wait) changed_.wait_for(lock, limit, ready);
        if (commands_.empty()) return false;
        consume(std::move(commands_.front()));
        commands_.pop_front();
        return true;
    }

    template <typename Matches>
    void discard_if(Matches matches) {
        std::lock_guard<std::mutex> lock(mutex_);
        discard_matching(matches);
    }

    // A prefill worker can observe completion or consume queued controls while
    // leaving ordinary commands in their original order.
    template <typename Ready, typename Matches>
    std::size_t discard_for(std::chrono::milliseconds limit, Ready ready, Matches matches) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (limit != std::chrono::milliseconds::zero())
            changed_.wait_for(lock, limit, [&] { return ready(commands_.size()); });
        discard_matching(matches);
        return commands_.size();
    }

private:
    template <typename Matches>
    void discard_matching(Matches& matches) {
        for (auto command = commands_.begin(); command != commands_.end();) {
            if (matches(*command)) command = commands_.erase(command);
            else ++command;
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Command> commands_;
    bool closed_ = false;
};

}  // namespace scream
