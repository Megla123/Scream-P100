// nc_quant_experts.cpp — offline CPU converter: NemoChonk GGUF MXFP4 routed experts -> Strata S_K sidecar.
// Usage: nc-quant-experts --gguf FIRST_SHARD.gguf --out experts-s2k.bin [--layers 29] [--bits 2|3|4] [--threads N]
// Sidecar layout (little-endian):
//   Header (4096 B): magic "NCSKEX01", version=1, layers=29 (28 trunk + MTP), experts=512,
//                    latent=768, inter=4096, code=bits (2/3/4 = S2_K/S3_K/S4_K), bits, w1_rows=4096, w2_rows=768,
//                    blob_bytes, data_offset=4096, reserved
//   Data at 4096: for each layer moe_idx 0..27 (GGUF block order) then MTP row 28:
//                 for each expert e 0..511: w1 S_K rows [inter][latent] then w2 S_K rows [latent][inter].
#include "nc_gguf.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace strata::nemochonk;

static uint16_t f32_to_fp16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 127 - 14; while (!(mant & 0x400u)) { mant <<= 1; --exp; } mant &= 0x3FFu; bits = sign | (exp << 23) | (mant << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

static size_t sk_sb_bytes(int bits) { return (bits == 4) ? 134 : (bits == 3 ? 102 : 70); }

// Encode one row of n (n % 256 == 0) floats as S_K superblocks (S2_K 70B, S3_K 102B, S4_K 134B).
static void encode_sk_row(const float* row, size_t n, int bits, uint8_t* dst) {
    const size_t sb_bytes = sk_sb_bytes(bits);
    const size_t n_sb = n / 256;
    const int maxq = (1 << bits) - 1;
    const float half = (float)maxq * 0.5f;
    for (size_t s = 0; s < n_sb; ++s) {
        const float* w = row + s * 256;
        uint8_t* d = dst + s * sb_bytes;
        float scl[4] = {0, 0, 0, 0}, dmax = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const float* wg = w + g * 64;
            float amax = 0.0f;
            for (int j = 0; j < 64; ++j) {
                float a = std::fabs(wg[j]);
                if (a > amax) amax = a;
            }
            scl[g] = amax / half;
            if (scl[g] > dmax) dmax = scl[g];
        }
        uint16_t d_bits = f32_to_fp16(dmax);
        float D = fp16_to_f32(d_bits);
        if (!(D > 0.0f)) { std::memset(d, 0, sb_bytes); continue; }
        std::memcpy(d, &d_bits, 2);
        for (int g = 0; g < 4; ++g) {
            int ug = (int)std::lround(scl[g] * (255.0f / D));
            if (scl[g] > 0.0f && ug < 1) ug = 1;
            if (ug > 255) ug = 255;
            d[2 + g] = (uint8_t)ug;
        }
        uint8_t* pl = d + 6;
        std::memset(pl, 0, sb_bytes - 6);
        for (int g = 0; g < 4; ++g) {
            float eff = D * ((float)d[2 + g] / 255.0f);
            float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            for (int j = 0; j < 64; ++j) {
                int q = (int)std::lround(w[g * 64 + j] * inv + half);
                q = std::max(0, std::min(maxq, q));
                int idx = g * 64 + j;
                if (bits == 2) {
                    pl[idx >> 2] |= (uint8_t)(q << (2 * (idx & 3)));
                } else if (bits == 3) {
                    pl[idx >> 2] |= (uint8_t)((q & 3) << (2 * (idx & 3)));
                    if (q & 4) pl[64 + (idx >> 3)] |= (uint8_t)(1u << (idx & 7));
                } else {
                    pl[idx >> 1] |= (uint8_t)(q << (4 * (idx & 1)));
                }
            }
        }
    }
}

static void decode_sk_row(const uint8_t* raw, int bits, float* out, size_t n) {
    const size_t sb_bytes = sk_sb_bytes(bits);
    const size_t n_sb = n / 256;
    const int maxq = (1 << bits) - 1;
    const float half = (float)maxq * 0.5f;
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* d = raw + s * sb_bytes;
        uint16_t db; std::memcpy(&db, d, 2);
        float D = fp16_to_f32(db);
        const uint8_t* pl = d + 6;
        for (int g = 0; g < 4; ++g) {
            float eff = D * ((float)d[2 + g] / 255.0f);
            for (int j = 0; j < 64; ++j) {
                int idx = g * 64 + j;
                int q;
                if (bits == 2) {
                    q = (pl[idx >> 2] >> (2 * (idx & 3))) & 3;
                } else if (bits == 3) {
                    q = (pl[idx >> 2] >> (2 * (idx & 3))) & 3;
                    q |= ((pl[64 + (idx >> 3)] >> (idx & 7)) & 1) << 2;
                } else {
                    q = (pl[idx >> 1] >> (4 * (idx & 1))) & 15;
                }
                out[s * 256 + idx] = ((float)q - half) * eff;
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string gguf_path, out_path;
    int bits = 2, nthreads = 0, max_layers = 29;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--gguf") gguf_path = nx();
        else if (a == "--out") out_path = nx();
        else if (a == "--bits") bits = std::atoi(nx().c_str());
        else if (a == "--threads") nthreads = std::atoi(nx().c_str());
        else if (a == "--layers") max_layers = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (gguf_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: nc-quant-experts --gguf FIRST_SHARD.gguf --out FILE [--bits 2|3|4] [--threads N] [--layers N]\n");
        return 2;
    }
    if (bits < 2 || bits > 4) { std::fprintf(stderr, "--bits must be 2, 3 or 4 (S2_K/S3_K/S4_K)\n"); return 2; }
    GgufDir gg;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!gg.open(gguf_path, err)) { std::fprintf(stderr, "gguf open: %s\n", err.c_str()); return 1; }
    const int L = gg.cfg.expert_latent_dim, I = gg.cfg.expert_hidden_dim, E = gg.cfg.num_experts;
    std::vector<std::string> prefixes;
    for (const auto& b : gg.cfg.blocks) {
        if (b.ffn == FfnKind::MOE) prefixes.push_back("blk." + std::to_string(b.block_idx));
    }
    const int trunk_layers = (int)prefixes.size();
    if (gg.cfg.has_mtp && !gg.cfg.mtp_prefix.empty()) prefixes.push_back(gg.cfg.mtp_prefix);
    const int layers = std::min((int)prefixes.size(), max_layers);
    const size_t sb = sk_sb_bytes(bits);
    const size_t w1_bytes = (size_t)I * (size_t)(L / 256) * sb;
    const size_t w2_bytes = (size_t)L * (size_t)(I / 256) * sb;
    const size_t blob_bytes = w1_bytes + w2_bytes;
    const size_t data_off = 4096;
    const size_t total_bytes = data_off + (size_t)layers * (size_t)E * blob_bytes;
    if (nthreads <= 0) nthreads = std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2));
    std::fprintf(stderr, "nc-quant-experts: %d layers (%d trunk + %d MTP), %d experts, L=%d I=%d, S%d_K blob=%zu B, total %.2f GiB, %d threads\n",
                 layers, trunk_layers, layers - trunk_layers, E, L, I, bits, blob_bytes, total_bytes / 1073741824.0, nthreads);

    int ofd = ::open(out_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (ofd < 0) { std::perror("open out"); return 1; }
    if (::ftruncate(ofd, (off_t)total_bytes) != 0) { std::perror("ftruncate"); return 1; }
    // header
    std::vector<uint8_t> hdr(data_off, 0);
    std::memcpy(hdr.data(), "NCSKEX01", 8);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(hdr.data() + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { std::memcpy(hdr.data() + off, &v, 8); };
    put32(8, 1); put32(12, (uint32_t)layers); put32(16, (uint32_t)E); put32(20, (uint32_t)L);
    put32(24, (uint32_t)I); put32(28, (uint32_t)bits); put32(32, (uint32_t)bits); put32(36, (uint32_t)I); put32(40, (uint32_t)L);
    put64(48, blob_bytes); put64(56, data_off);
    if (::pwrite(ofd, hdr.data(), data_off, 0) != (ssize_t)data_off) { std::perror("pwrite header"); return 1; }

    // open source shard fds
    std::vector<int> sfds;
    for (const auto& p : gg.shard_paths) { int fd = ::open(p.c_str(), O_RDONLY); if (fd < 0) { std::perror("open shard"); return 1; } sfds.push_back(fd); }

    std::atomic<int> next_job{0}, done{0};
    std::atomic<int> failed{0};
    const int njobs = layers * E;
    auto worker = [&]() {
        std::vector<uint8_t> raw(2 * 1024 * 1024);
        std::vector<float> f32((size_t)std::max((size_t)I * L, (size_t)L * I));
        std::vector<uint8_t> outblob(blob_bytes);
        for (;;) {
            int ji = next_job.fetch_add(1);
            if (ji >= njobs) break;
            int layer = ji / E, e = ji % E;
            const std::string& pref = prefixes[(size_t)layer];
            const std::string up_name = pref + ".ffn_up_exps.weight";
            const std::string dn_name = pref + ".ffn_down_exps.weight";
            auto itu = gg.tensors.find(up_name), itd = gg.tensors.find(dn_name);
            if (itu == gg.tensors.end() || itd == gg.tensors.end() || itu->second.type != GgmlType::MXFP4 || itd->second.type != GgmlType::MXFP4) {
                std::fprintf(stderr, "expert %s missing/unsupported type\n", up_name.c_str());
                failed++; break;
            }
            const size_t raw_w1 = (size_t)I * (size_t)L / 32 * 17;
            const size_t raw_w2 = (size_t)L * (size_t)I / 32 * 17;
            size_t need_raw = std::max(raw_w1, raw_w2);
            if (raw.size() < need_raw) raw.resize(need_raw);
            auto read_expert = [&](const GgufTensorInfo& ti, int ex, size_t nbytes, std::vector<uint8_t>& dst) -> bool {
                uint64_t off = ti.file_offset + (uint64_t)ex * nbytes;
                ssize_t got = ::pread(sfds[(size_t)ti.shard_idx], dst.data(), nbytes, (off_t)off);
                return got == (ssize_t)nbytes;
            };
            if (!read_expert(itu->second, e, raw_w1, raw)) {
                std::fprintf(stderr, "read failed %s w1 expert %d\n", pref.c_str(), e);
                failed++; break;
            }
            // w1: rows=I, cols=L; encode row by row
            GgufDir::dequant_to_f32(GgmlType::MXFP4, raw.data(), (int64_t)I * L, f32.data());
            for (int r = 0; r < I; ++r) encode_sk_row(f32.data() + (size_t)r * L, (size_t)L, bits, outblob.data() + (size_t)r * (L / 256) * sb);
            if (!read_expert(itd->second, e, raw_w2, raw)) {
                std::fprintf(stderr, "read failed %s w2 expert %d\n", pref.c_str(), e);
                failed++; break;
            }
            uint8_t* w2out = outblob.data() + w1_bytes;
            GgufDir::dequant_to_f32(GgmlType::MXFP4, raw.data(), (int64_t)L * I, f32.data());
            for (int r = 0; r < L; ++r) encode_sk_row(f32.data() + (size_t)r * I, (size_t)I, bits, w2out + (size_t)r * (I / 256) * sb);
            uint64_t off = data_off + (uint64_t)ji * blob_bytes;
            if (::pwrite(ofd, outblob.data(), blob_bytes, (off_t)off) != (ssize_t)blob_bytes) {
                std::fprintf(stderr, "write failed %s expert %d\n", pref.c_str(), e);
                failed++; break;
            }
            int d = done.fetch_add(1) + 1;
            if (d % 512 == 0) std::fprintf(stderr, "  %d / %d experts\n", d, njobs);
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    for (int fd : sfds) ::close(fd);
    ::fsync(ofd); ::close(ofd);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (failed) { std::fprintf(stderr, "FAILED: %d jobs\n", failed.load()); return 1; }
    std::fprintf(stderr, "WROTE %s: %zu B (%.2f GiB) in %.1f s\n", out_path.c_str(), total_bytes, total_bytes / 1073741824.0, secs);

    // self-check: decode first expert w1 row 0 back and compare cosine to source MXFP4 row
    {
        auto itu = gg.tensors.find(prefixes[0] + ".ffn_up_exps.weight");
        if (itu != gg.tensors.end()) {
            const size_t raw_w1 = (size_t)I * (size_t)L / 32 * 17;
            std::vector<uint8_t> raw(raw_w1), row_bytes((L / 256) * sb);
            std::vector<float> full((size_t)I * L), dec(L);
            int fd = ::open(gg.shard_paths[(size_t)itu->second.shard_idx].c_str(), O_RDONLY);
            if (::pread(fd, raw.data(), raw_w1, (off_t)itu->second.file_offset) == (ssize_t)raw_w1) {
                GgufDir::dequant_to_f32(GgmlType::MXFP4, raw.data(), (int64_t)I * L, full.data());
                encode_sk_row(full.data(), (size_t)L, bits, row_bytes.data());
                decode_sk_row(row_bytes.data(), bits, dec.data(), (size_t)L);
                double dot = 0, na = 0, nb = 0;
                for (int j = 0; j < L; ++j) { dot += (double)full[j] * dec[j]; na += (double)full[j]*full[j]; nb += (double)dec[j]*dec[j]; }
                std::fprintf(stderr, "self-check row0 cosine %.6f\n", dot / std::sqrt(na * nb + 1e-30));
            }
            ::close(fd);
        }
    }
    return 0;
}
