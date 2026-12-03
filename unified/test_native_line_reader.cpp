#include "../engine/core/native_line_reader.hpp"
#include "../engine/tools/sfnx_input.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

class Pipe {
public:
    Pipe() {
        if (pipe(descriptors_) != 0) throw std::system_error(errno, std::generic_category(), "pipe");
    }

    ~Pipe() {
        close_writer();
        close(descriptors_[0]);
    }

    int input() const { return descriptors_[0]; }

    void write_text(std::string_view input) const {
        while (!input.empty()) {
            const auto count = write(descriptors_[1], input.data(), input.size());
            if (count < 0) {
                if (errno == EINTR) continue;
                throw std::system_error(errno, std::generic_category(), "write test input");
            }
            input.remove_prefix(static_cast<std::size_t>(count));
        }
    }

    void close_writer() {
        if (descriptors_[1] >= 0) close(descriptors_[1]);
        descriptors_[1] = -1;
    }

private:
    int descriptors_[2];
};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() try {
    using namespace std::chrono_literals;
    {
        const std::vector<std::string_view> chunks{"{\"tokens\":[", "1]}\n{\"max\":0}\n"};
        std::size_t next = 0;
        std::string frame;
        scream::read_native_lines([&](char* buffer, std::size_t capacity) {
            const auto chunk = chunks.at(next++);
            return chunk.copy(buffer, capacity);
        }, [&](std::string line) {
            frame = std::move(line);
            return false;
        });
        check(next == 2 && frame == "{\"tokens\":[1]}", "a second socket frame changed the first request");
    }
    {
        Pipe pipe;
        std::vector<std::string> lines;
        std::promise<void> ended;
        auto on_end = ended.get_future();
        scream::NativeLineReader reader(pipe.input());
        reader.start([&](std::string text) { lines.push_back(std::move(text)); }, [&] { ended.set_value(); });
        const std::string long_line(195001, '7');
        pipe.write_text("first\n\n");
        pipe.write_text(long_line);
        pipe.write_text("\nlast");
        pipe.close_writer();
        check(on_end.wait_for(2s) == std::future_status::ready, "reader did not observe EOF");
        reader.finish();
        check(lines == std::vector<std::string>{"first", "", long_line, "last"},
              "line framing changed on a large line or an unterminated final line");
    }
    {
        Pipe pipe;
        sfnx::Input input;
        scream::NativeLineReader reader(pipe.input());
        reader.start([&](std::string line) { input.submit(std::move(line)); }, [&] { input.close_input(); });
        pipe.write_text("GEN 5 1,2\r\nST");
        pipe.write_text("OP\nQUIT\n");
        std::string command;
        long seq = 0;
        check(input.next(command, seq, true, 2s) && command == "GEN 5 1,2" && seq == 1,
              "the native reader changed request framing or sequence numbering");
        input.begin(seq);
        check(input.next(command, seq, true, 2s) && command == "QUIT" && input.stop_now,
              "STOP did not reach the running request");
        reader.finish();   // The producer's pipe remains open.
        check(input.closed(), "the reader did not close its queue on shutdown");
    }
    {
        Pipe pipe;
        std::promise<void> ended;
        auto on_end = ended.get_future();
        scream::NativeLineReader reader(pipe.input());
        reader.start([](std::string) { throw std::runtime_error("reader callback failed"); },
                     [&] { ended.set_value(); });
        pipe.write_text("QUIT\n");
        check(on_end.wait_for(2s) == std::future_status::ready, "reader failure did not wake the engine");
        try {
            reader.finish();
            check(false, "reader failure was lost");
        } catch (const std::runtime_error& error) {
            check(std::string(error.what()) == "reader callback failed", "wrong reader failure");
        }
    }
    {
        std::promise<void> ended;
        auto on_end = ended.get_future();
        scream::NativeLineReader reader(-1);
        reader.start([](std::string) { throw std::runtime_error("unexpected command"); },
                     [&] { ended.set_value(); });
        check(on_end.wait_for(2s) == std::future_status::ready, "a closed input descriptor did not report EOF");
        reader.finish();
    }
    {
        scream::CommandInbox<std::string> inbox;
        inbox.push("GEN first");
        inbox.push("BSTOP 1");
        inbox.push("GEN second");
        inbox.discard_if([](const std::string& line) { return line == "BSTOP 1"; });
        std::atomic<bool> finished{false};
        auto prefill = std::async(std::launch::async, [&] {
            return inbox.discard_for(5s, [&](std::size_t size) { return finished.load() || size != 2; },
                                     [](const std::string&) { return false; });
        });
        inbox.publish([&] { finished = true; });
        check(prefill.wait_for(2s) == std::future_status::ready && prefill.get() == 2,
              "a completed prefill did not wake the command waiter");
        inbox.close();
        check(!inbox.drained(), "closing the inbox discarded accepted commands");
        std::string line;
        check(inbox.next(line, true) && line == "GEN first", "filtering changed command order");
        check(inbox.next(line, true) && line == "GEN second", "filtering removed an ordinary command");
        check(!inbox.next(line, true) && inbox.drained(), "drained inbox failed to report EOF");
    }
    std::puts("Native line framing, control dispatch, and shutdown passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
