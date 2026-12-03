#pragma once

#include "native_line_framing.hpp"

#include <cerrno>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

namespace scream {

// Read the worker's command descriptor without holding a stdio lock. The
// shutdown event wakes a blocked reader even while the client keeps stdin open.
class NativeLineReader {
public:
    explicit NativeLineReader(int input = STDIN_FILENO)
        : input_(open_descriptor(input)), wake_(input_ >= 0 ? eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK) : -1) {
        if (input_ >= 0 && wake_ < 0) throw std::system_error(errno, std::generic_category(), "worker input eventfd");
    }

    ~NativeLineReader() {
        stop();
        if (wake_ >= 0) close(wake_);
    }

    NativeLineReader(const NativeLineReader&) = delete;
    NativeLineReader& operator=(const NativeLineReader&) = delete;

    template <typename Line, typename Closed>
    void start(Line on_line, Closed on_closed) {
        start(std::move(on_line), std::move(on_closed), [] {});
    }

    template <typename Line, typename Closed, typename Start>
    void start(Line on_line, Closed on_closed, Start on_start) {
        if (started_) throw std::logic_error("worker input already started");
        thread_ = std::thread([this, line = std::move(on_line), closed = std::move(on_closed),
                              start = std::move(on_start)]() mutable {
            try {
                start();
                read_lines(line);
            } catch (...) {
                failure_ = std::current_exception();
            }
            closed();
        });
        started_ = true;
    }

    void finish() {
        stop();
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    static int open_descriptor(int descriptor) {
        int flags;
        do {
            flags = fcntl(descriptor, F_GETFD);
        } while (flags < 0 && errno == EINTR);
        if (flags >= 0) return descriptor;
        if (errno == EBADF) return -1;
        throw std::system_error(errno, std::generic_category(), "worker input descriptor");
    }

    void stop() noexcept {
        if (!thread_.joinable()) return;
        if (wake_ >= 0) {
            const std::uint64_t signal = 1;
            while (write(wake_, &signal, sizeof signal) < 0 && errno == EINTR) {}
        }
        thread_.join();
    }

    template <typename Line>
    void read_lines(Line& on_line) {
        if (input_ < 0) return;
        pollfd descriptors[] = {{input_, POLLIN, 0}, {wake_, POLLIN, 0}};
        read_native_lines([&](char* buffer, std::size_t capacity) -> ssize_t {
            for (;;) {
                const int ready = poll(descriptors, 2, -1);
                if (ready < 0) {
                    if (errno == EINTR) continue;
                    throw std::system_error(errno, std::generic_category(), "poll worker input");
                }
                if (descriptors[1].revents != 0) return -1;
                const auto count = read(input_, buffer, capacity);
                if (count >= 0) return count;
                if (errno != EINTR && errno != EAGAIN)
                    throw std::system_error(errno, std::generic_category(), "read worker input");
            }
        }, [&](std::string line) {
            on_line(std::move(line));
            return true;
        });
    }

    const int input_;
    const int wake_;
    bool started_ = false;
    std::thread thread_;
    std::exception_ptr failure_;
};

}  // namespace scream
