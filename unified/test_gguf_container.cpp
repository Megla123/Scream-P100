#include "../shared/gguf_index.hpp"
#include "../shared/gguf_shards.hpp"
#include "../shared/packed_iq4_nl.hpp"
#include "../shared/packed_q8.hpp"
#include "../shared/ple_rows.hpp"
#ifdef SCREAM_TEST_STRATA_GGUF
#include "strata/artifact/gguf_reader.hpp"
#endif

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

namespace {

struct Fixture {
    std::vector<char> bytes;

    template <typename T> void append(T value) {
        const char* p = reinterpret_cast<const char*>(&value);
        bytes.insert(bytes.end(), p, p + sizeof(value));
    }

    void text(std::string_view value) {
        append<uint64_t>(value.size());
        bytes.insert(bytes.end(), value.begin(), value.end());
    }

    void property(std::string_view key, uint32_t kind) {
        text(key);
        append(kind);
    }

    void array(std::string_view key, uint32_t kind, uint64_t count) {
        property(key, 9);
        append(kind);
        append(count);
    }

    size_t model() {
        append<uint32_t>(0x46554747);
        append<uint32_t>(3);
        append<uint64_t>(1);
        append<uint64_t>(6);
        property("general.alignment", 4);
        append<uint32_t>(64);
        property("general.architecture", 8);
        text("inkling");
        property("attention.factor", 6);
        append<float>(0.5f);
        array("tokenizer.ggml.tokens", 8, 2);
        text("a");
        text("b");
        array("block.sizes", 11, 2);
        append<int64_t>(-1);
        append<int64_t>(3);
        array("block.scales", 12, 2);
        append<double>(0.25);
        append<double>(0.75);
        text("block.weight");
        const size_t rank_offset = bytes.size();
        append<uint32_t>(1);
        append<uint64_t>(32);
        append<uint32_t>(8);
        append<uint64_t>(0);
        bytes.resize((bytes.size() + 63) / 64 * 64);
        bytes.resize(bytes.size() + 34, 71);
        return rank_offset;
    }
};

struct TypeInfo { uint64_t block, bytes; };
TypeInfo type_info(uint32_t type) {
    if (type != 8) throw std::runtime_error("unexpected quantization");
    return {32, 34};
}

// An unaligned mapped row with different scales for consecutive blocks.
bool check_packed_q8() {
    std::array<uint8_t, 103> input{};
    const uint16_t scales[] = {0x3c00, 0xc000, 0x8000};
    std::array<float, 96> output{};
    for (int block = 0; block < 3; ++block) {
        auto* packed = input.data() + 1 + block * 34;
        std::memcpy(packed, scales + block, sizeof(scales[0]));
        for (int i = 0; i < 32; ++i) packed[2 + i] = static_cast<uint8_t>(-128 + i * 8);
    }
    int block = 0;
    scream::decode_q8_0(input.data() + 1, output.data(), output.size(), [&](uint16_t bits) {
        if (bits != scales[block++]) throw std::runtime_error("unexpected fp16 scale");
        return bits == 0x3c00 ? 1.0f : bits == 0xc000 ? -2.0f : -0.0f;
    });
    for (int i = 0; i < 32; ++i) {
        const float value = -128 + i * 8;
        if (output[i] != value || output[32 + i] != -2.0f * value || output[64 + i] != 0.0f ||
            std::signbit(output[64 + i]) != (value >= 0.0f)) return false;
    }
    return block == 3;
}

bool check_layer_embedding_rows() {
    constexpr int64_t eos = 41, image = 52;
    constexpr uint64_t multipliers[] = {5, 19, UINT64_MAX};
    constexpr uint64_t vocab[] = {17, 19, 23, 29};
    constexpr uint64_t offsets[] = {0, 17, 36, 59};
    struct Tokens {
        int64_t current, newest, oldest;
        int64_t recent, older;
    };
    const Tokens cases[] = {
        {eos, 73, 0, 73, 0},
        {image, eos, 64, eos, eos},
        {image, 0, -1, 0, eos},
        {0, -1, 7, eos, eos},
        {int64_t{1} << 35, image, eos, image, eos},
    };
    for (const auto& tokens : cases) {
        const auto bigram = (uint64_t(tokens.current) * 5) ^ (uint64_t(tokens.recent) * 19);
        const auto trigram = bigram ^ (uint64_t(tokens.older) * UINT64_MAX);
        const uint64_t expected[] = {
            bigram % 17, bigram % 19 + 17, trigram % 23 + 36, trigram % 29 + 59,
        };
        int next = 0;
        bool equal = true;
        scream::visit_ple_rows<3, 2>(tokens.current, eos, multipliers, vocab, offsets,
            [&](int distance) { return distance == 1 ? tokens.newest : tokens.oldest; },
            [&](int head, uint64_t row) {
                equal = equal && next < 4 && head == next && row == expected[next];
                ++next;
            });
        if (!equal || next != 4) return false;
    }
    return true;
}

bool check_packed_iq4_nl() {
    constexpr int values[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::array<uint8_t, 37> input{};
    const uint16_t scales[] = {0x4000, 0x8000};
    for (int block = 0; block < 2; ++block) {
        auto* packed = input.data() + 1 + block * 18;
        std::memcpy(packed, scales + block, sizeof(scales[0]));
        for (int i = 0; i < 16; ++i) packed[2 + i] = static_cast<uint8_t>(((15 - i) << 4) | i);
    }
    std::array<float, 64> output{};
    scream::decode_iq4_nl(input.data() + 1, output.data(), output.size(),
                         [](uint16_t bits) { return bits == 0x4000 ? 2.0f : -0.0f; });
    for (int i = 0; i < 16; ++i) {
        if (output[i] != 2.0f * values[i] || output[i + 16] != 2.0f * values[15 - i] ||
            output[i + 32] != 0.0f || output[i + 48] != 0.0f ||
            std::signbit(output[i + 32]) != (values[i] > 0) ||
            std::signbit(output[i + 48]) != (values[15 - i] > 0)) return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_layer_embedding_rows() || !check_packed_iq4_nl()) {
        std::fprintf(stderr, "per-layer embedding row selection or IQ4_NL decoding differs\n");
        return 1;
    }
    if (!check_packed_q8()) {
        std::fprintf(stderr, "packed Q8_0 row decoding differs\n");
        return 1;
    }
    const char* tmp = std::getenv("TMPDIR");
    std::string path = std::string(tmp ? tmp : "/tmp") + "/scream-gguf-fixture-XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) return 1;
    close(fd);
    struct RemoveFixture {
        std::string path;
        ~RemoveFixture() { std::remove(path.c_str()); }
    } remove_fixture{path};
    const auto save = [&](const Fixture& fixture) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file.write(fixture.bytes.data(), fixture.bytes.size())) throw std::runtime_error("fixture write failed");
    };
    using namespace scream::gguf;
    const std::string first = "/models/weight-00001-of-00002.gguf";
    const std::string second = "/models/weight-00002-of-00002.gguf";
    const std::string ordinary = "/models/old-00001-of-00002/weight.gguf";
    const std::vector<std::string> shards{first, second};
    if (shard_paths(first, ShardSelection::from_first) != shards ||
        shard_paths(second, ShardSelection::from_any) != shards ||
        shard_paths(second, ShardSelection::from_valid_member) != shards ||
        shard_paths(second, ShardSelection::from_first) != std::vector<std::string>{second} ||
        discover_shards("weight-00003-of-00002.gguf", ShardSelection::from_valid_member) ||
        shard_paths(ordinary, ShardSelection::from_first) != std::vector<std::string>{ordinary}) return 1;
    Fixture fixture;
    const size_t rank = fixture.model();
    save(fixture);
    for (const auto policy : {ArrayMetadata::integers, ArrayMetadata::integers_and_tokens, ArrayMetadata::all}) {
        const Mapping file(path);
        Metadata metadata;
        const auto tensors = index_shard(file, &metadata, policy, type_info);
        if (tensors.size() != 1 || tensors[0].name != "block.weight" || tensors[0].ne[0] != 32 ||
            tensors[0].size != 34 || (tensors[0].offset % 64) != 0 || file.base()[tensors[0].offset] != 71 ||
            metadata.keys.size() != 6 || metadata.strings.at("general.architecture") != "inkling" ||
            metadata.floats.at("attention.factor") != 0.5 ||
            metadata.integer_arrays.at("block.sizes") != std::vector<uint64_t>{UINT64_MAX, 3}) return 1;
        if (policy == ArrayMetadata::integers) {
            if (!metadata.string_arrays.empty()) return 1;
        } else if (metadata.string_arrays.at("tokenizer.ggml.tokens") != std::vector<std::string>{"a", "b"}) return 1;
        if (policy == ArrayMetadata::all) {
            if (metadata.float_arrays.at("block.scales") != std::vector<double>{0.25, 0.75}) return 1;
        } else if (!metadata.float_arrays.empty()) return 1;
        if (index_shard(file, nullptr, policy, type_info).front().offset != tensors[0].offset) return 1;
    }

#ifdef SCREAM_TEST_STRATA_GGUF
    {
        const strata::GgufFile file(path);
        const auto* weight = file.find("block.weight");
        const auto& metadata = file.metadata();
        if (file.version() != 3 || file.alignment() != 64 || file.data_start() % 64 != 0 || !weight ||
            weight->shape != std::vector<uint64_t>{32} || weight->type != 8 || weight->offset != 0 ||
            file.tensor_data(*weight)[0] != 71 || metadata.at("block.sizes").items[0].u != UINT64_MAX ||
            metadata.at("block.scales").items[1].f != 0.75 ||
            metadata.at("tokenizer.ggml.tokens").items[1].s != "b") return 1;
    }
    Fixture metadata_only;
    metadata_only.append<uint32_t>(0x46554747);
    metadata_only.append<uint32_t>(3);
    metadata_only.append<uint64_t>(0);
    metadata_only.append<uint64_t>(1);
    metadata_only.array("nested", 9, 1);
    metadata_only.append<uint32_t>(4);
    metadata_only.append<uint64_t>(1);
    metadata_only.append<uint32_t>(7);
    save(metadata_only);
    {
        const strata::GgufFile file(path);
        if (!file.tensors().empty() || file.data_start() != metadata_only.bytes.size() ||
            file.metadata().at("nested").items[0].items[0].u != 7) return 1;
    }
#endif

    const auto rejects = [&](const Fixture& bad) {
        save(bad);
        try {
            const Mapping file(path);
            index_shard(file, nullptr, ArrayMetadata::integers, type_info);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    Fixture bad = fixture;
    bad.bytes[rank] = 5;
    if (!rejects(bad)) return 1;
    bad = fixture;
    bad.bytes.resize(bad.bytes.size() - 1);
    if (!rejects(bad)) return 1;
    bad = fixture;
    bad.bytes[24] = static_cast<char>(0xff);   // First metadata key length
    if (!rejects(bad)) return 1;
    std::puts("Shared GGUF indexing, metadata filtering, and extent checks passed");
}
