#include "../shared/image_embeddings.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <system_error>
#include <utility>
#include <unistd.h>

struct TemporaryFile {
    std::string path = (std::filesystem::temp_directory_path() / "scream-image-XXXXXX").string();
    int descriptor = mkstemp(path.data());

    ~TemporaryFile() {
        if (descriptor < 0) return;
        close(descriptor);
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

template <typename T, std::size_t Size>
void write(std::ofstream& file, const std::array<T, Size>& values) {
    file.write(reinterpret_cast<const char*>(values.data()), sizeof(T) * values.size());
}

int main() {
    using scream::EmbeddingRead;
    using scream::EmbeddingValues;
    using scream::ImageEmbeddingRecord;

    TemporaryFile fixture;
    if (fixture.descriptor < 0) return 1;
    const int32_t magic = scream::sve1_magic;
    const std::array<int32_t, 5> first{magic, 2, 2, 1, 2}, second{magic, 1, 1, 1, 2};
    const std::array<float, 4> rows_a{1, 2, 3, 4};
    const std::array<float, 2> rows_b{5, 6};
    {
        std::ofstream stream(fixture.path, std::ios::binary | std::ios::trunc);
        write(stream, first);
        write(stream, rows_a);
        write(stream, second);
        write(stream, rows_b);
    }

    std::vector<float> values;
    std::vector<ImageEmbeddingRecord> records;
    if (scream::read_sve1_embeddings(fixture.path, 2, 3, records, values) != EmbeddingRead::complete ||
        records.size() != 2 || values != std::vector<float>{1, 2, 3, 4, 5, 6}) return 1;
    if (records[0].grid_x != 2 || records[0].grid_y != 1 || records[0].value_offset != 0 ||
        records[1].value_offset != 4) return 1;

    const std::vector<int64_t> ids{5, 99, 99, 6, 99, 7};
    std::vector<std::size_t> text;
    std::vector<std::pair<std::size_t, std::size_t>> mapped;
    const auto layout = scream::map_image_prompt(ids, int64_t{99}, records,
        [&](std::size_t pos) { text.push_back(pos); },
        [&](std::size_t pos, const ImageEmbeddingRecord& image, std::size_t index) {
            if (image.value_offset == records[index].value_offset) mapped.emplace_back(pos, image.value_offset);
        });
    if (!layout.empty() || text != std::vector<std::size_t>{0, 3, 5} ||
        mapped != std::vector<std::pair<std::size_t, std::size_t>>{{1, 0}, {4, 4}}) return 1;
    const auto ignored_text = [](std::size_t) {};
    const auto ignored_image = [](std::size_t, const ImageEmbeddingRecord&, std::size_t) {};
    std::vector<int> adjacent{1, 99, 99, 99, 2};
    const auto rewritten = scream::map_image_prompt(adjacent, 99, records, ignored_text,
        [&](std::size_t pos, const ImageEmbeddingRecord& image, std::size_t index) {
            for (int row = 0; row < image.rows; ++row) adjacent[pos + row] = static_cast<int>(100 + index);
        });
    if (!rewritten.empty() || adjacent != std::vector<int>{1, 100, 100, 101, 2}) return 1;
    if (scream::map_image_prompt(std::vector<int>{1, 99, 2, 99, 99, 3}, 99, records, ignored_text, ignored_image).empty() ||
        scream::map_image_prompt(std::vector<int>{1, 99}, 99, records, ignored_text, ignored_image).empty()) return 1;

    if (scream::read_sve1_embeddings(fixture.path, 3, 3, records, values) != EmbeddingRead::invalid_header ||
        scream::read_sve1_embeddings(fixture.path, 2, 1, records, values) != EmbeddingRead::too_many_rows ||
        !values.empty()) return 1;

    {
        std::ofstream stream(fixture.path, std::ios::binary | std::ios::trunc);
        write(stream, first);
        write(stream, rows_b);
    }
    if (scream::read_sve1_embeddings(fixture.path, 2, 3, records, values) != EmbeddingRead::short_payload ||
        !values.empty()) return 1;
    {
        std::ofstream stream(fixture.path, std::ios::binary | std::ios::trunc);
        write(stream, second);
        write(stream, std::array<float, 2>{std::numeric_limits<float>::infinity(), 1});
    }
    if (scream::read_sve1_embeddings(fixture.path, 2, 1, records, values, EmbeddingValues::finite) != EmbeddingRead::nonfinite ||
        scream::read_sve1_embeddings(fixture.path, 2, 1, records, values) != EmbeddingRead::complete) return 1;

    {
        std::ofstream stream(fixture.path, std::ios::binary | std::ios::trunc);
        write(stream, rows_a);
    }
    if (scream::read_sve1_embeddings(fixture.path, 2, 3, records, values) != EmbeddingRead::invalid_header ||
        scream::read_raw_embeddings(fixture.path, 2, 2, values) != EmbeddingRead::complete ||
        values != std::vector<float>{1, 2, 3, 4} ||
        scream::read_raw_embeddings(fixture.path, 3, 2, values) != EmbeddingRead::short_payload ||
        !values.empty()) return 1;
    std::puts("Image embedding formats, prompt binding, and malformed input checks passed");
}
