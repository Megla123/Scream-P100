#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace scream::gguf {

class Mapping {
public:
    explicit Mapping(const std::string& path) : path_(path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
        struct stat info{};
        if (fstat(fd, &info) != 0 || info.st_size <= 0 ||
            static_cast<uint64_t>(info.st_size) > std::numeric_limits<size_t>::max()) {
            close(fd);
            throw std::runtime_error("gguf: cannot determine the file size of " + path);
        }
        size_ = static_cast<size_t>(info.st_size);
        void* raw = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (raw == MAP_FAILED) throw std::runtime_error("gguf: cannot map " + path);
        base_ = static_cast<const uint8_t*>(raw);
    }

    ~Mapping() { if (size_) munmap(const_cast<uint8_t*>(base_), size_); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    Mapping(Mapping&& other) noexcept
        : path_(std::move(other.path_)), size_(std::exchange(other.size_, 0)), base_(other.base_) {}

    const std::string& path() const { return path_; }
    size_t size() const { return size_; }
    const uint8_t* base() const { return base_; }

private:
    std::string path_;
    size_t size_ = 0;
    const uint8_t* base_ = nullptr;
};

struct Metadata {
    std::set<std::string> keys;
    std::map<std::string, int64_t> integers;
    std::map<std::string, double> floats;
    std::map<std::string, std::string> strings;
    std::map<std::string, std::vector<uint64_t>> integer_arrays;
    std::map<std::string, std::vector<double>> float_arrays;
    std::map<std::string, std::vector<std::string>> string_arrays;
};

}  // namespace scream::gguf
