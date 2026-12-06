#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <sys/mman.h>
#include <vector>

#include "packed_rows_under_test.hpp"

namespace {

template <typename Run>
double measure(Run run, int iterations) {
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) run();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / iterations;
}

void run(int rows, bool q8) {
    constexpr int n = baseline::N, heads = baseline::PLE_HEADS, width = baseline::PLE_DIM;
    static_assert(n == candidate::N && heads == candidate::PLE_HEADS && width == candidate::PLE_DIM);
    constexpr int vocab = 3701;
    const int bytes = width / 32 * (q8 ? 34 : 18), block = q8 ? 34 : 18;
    std::vector<uint8_t> packed(size_t(heads) * vocab * bytes);
    std::mt19937 random(213);
    for (size_t offset = 0; offset < packed.size(); offset += block) {
        const uint16_t scale = 0x3000 | (random() & 1023);
        std::memcpy(packed.data() + offset, &scale, sizeof(scale));
        for (int i = 2; i < block; ++i) packed[offset + i] = uint8_t(random());
    }
    baseline::Tensor before_table{packed.data(), q8 ? baseline::T_Q8_0 : 20};
    candidate::Tensor after_table{packed.data(), q8 ? candidate::T_Q8_0 : 20};
    baseline::Model before{&before_table, {0x3928591583ULL, 0x758BF1BA13ULL, 0x142B231B33ULL}, {}, {}, 7, 17};
    for (int i = 0; i < heads; ++i) {
        before.ple_vocab[i] = vocab - (i % 5);
        before.ple_off[i] = size_t(i) * vocab;
    }
    candidate::Model after{&after_table, before.ple_mult, before.ple_vocab, before.ple_off, before.ple_eos, before.ple_image};
    baseline::Engine original{before};
    candidate::Engine updated{after};
    std::vector<int> tokens(rows);
    for (int r = 0; r < rows; ++r) {
        tokens[r] = (r % 41 == 13) ? baseline::IMAGE_TOK : (r % 11 == 5) ? before.ple_eos : (random() % vocab + 30);
    }
    const std::function<int(int)> token = [&](int pos) { return tokens[pos]; };
    std::vector<float> embedding(rows * n), result(rows * n);
    auto call_original = [&] { original.embed_rows(0, rows, token, embedding.data(), result.data()); };
    auto call_updated = [&] { updated.embed_rows(0, rows, token, embedding.data(), result.data()); };
    call_original();
    const auto expected = result;
    call_updated();
    if (std::memcmp(result.data(), expected.data(), result.size() * sizeof(float))) {
        const auto mismatch = std::mismatch(expected.begin(), expected.end(), result.begin(),
            [](const float& a, const float& b) { return std::memcmp(&a, &b, sizeof(float)) == 0; });
        std::fprintf(stderr, "PLE row parity failed at %d rows (Q8_0=%d), element %zu (baseline %a, candidate %a)\n",
                     rows, int(q8), static_cast<size_t>(mismatch.first - expected.begin()),
                     *mismatch.first, *mismatch.second);
        std::exit(2);
    }
    const int repetitions = std::max(2, 4096 / rows);
    for (int round = 0; round < 15; ++round) {
        double baseline_us, candidate_us;
        if (round % 2 == 0) {
            baseline_us = measure(call_original, repetitions);
            candidate_us = measure(call_updated, repetitions);
        } else {
            candidate_us = measure(call_updated, repetitions);
            baseline_us = measure(call_original, repetitions);
        }
        std::printf("%s/%d-rows,%d,%.6f,%.6f\n", q8 ? "q8_0" : "iq4_nl", rows, round, baseline_us, candidate_us);
    }
}

}  // namespace

int main() {
    for (int rows : {1, 8, 64, 256})
        for (bool q8 : {false, true})
            run(rows, q8);
}
