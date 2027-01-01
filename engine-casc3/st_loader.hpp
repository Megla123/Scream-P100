// Minimal safetensors + JSON loader for engine-casc3 (host side, mmap).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

namespace st {

struct Json {
    enum { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0;
    std::string s;
    std::vector<Json> a;
    std::map<std::string, Json> o;
    const Json* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
    long long i64(long long dflt = 0) const { return type == Num ? (long long)num : dflt; }
    double f64(double dflt = 0) const { return type == Num ? num : dflt; }
    bool boolean(bool dflt = false) const { return type == Bool ? b : dflt; }
    const std::string& str(const std::string& dflt = "") const {
        static const std::string empty;
        return type == Str ? s : (dflt.empty() ? empty : dflt);
    }
};

struct Parser {
    const char* p;
    const char* end;
    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    bool lit(const char* s, size_t n) const {
        return (size_t)(end - p) >= n && !std::memcmp(p, s, n);
    }
    Json value(int depth = 0) {
        ws();
        Json j;
        if (p >= end || depth > 64) return j;
        if (*p == '{') {
            j.type = Json::Obj; p++;
            ws();
            if (p < end && *p == '}') { p++; return j; }
            while (true) {
                ws();
                Json k = value(depth + 1);
                ws();
                if (p < end && *p == ':') p++;
                Json v = value(depth + 1);
                j.o[k.s] = std::move(v);
                ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == '}') p++;
                break;
            }
        } else if (*p == '[') {
            j.type = Json::Arr; p++;
            ws();
            if (p < end && *p == ']') { p++; return j; }
            while (true) {
                j.a.push_back(value(depth + 1));
                ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == ']') p++;
                break;
            }
        } else if (*p == '"') {
            j.type = Json::Str; p++;
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) {
                    p++;
                    char c = *p;
                    j.s += (c == 'n') ? '\n' : (c == 't') ? '\t' : (c == 'r') ? '\r' : c;
                    p++;
                } else j.s += *p++;
            }
            if (p < end) p++;
        } else if (lit("true", 4)) {
            j.type = Json::Bool; j.b = true; p += 4;
        } else if (lit("false", 5)) {
            j.type = Json::Bool; j.b = false; p += 5;
        } else if (lit("null", 4)) {
            p += 4;
        } else {
            j.type = Json::Num;
            const char* q = p;
            while (q < end && (*q == '-' || *q == '+' || *q == '.' || *q == 'e' ||
                                 *q == 'E' || (*q >= '0' && *q <= '9')))
                q++;
            double v = 0;
            auto r = std::from_chars(p, q, v);
            if (r.ec == std::errc()) j.num = v;
            p = q;
        }
        return j;
    }
};

inline Json parse_json(const char* data, size_t n) {
    Parser ps{data, data + n};
    return ps.value();
}
inline Json parse_json_file(const std::string& path) {
    // Fail-closed: callers treat this as the (required) config file, so an
    // unreadable/malformed file must never fall back to built-in defaults.
    auto fail = [&](const char* why) -> Json {
        std::fprintf(stderr, "st: cannot read %s: %s\n", path.c_str(), why);
        std::exit(1);
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) fail("open failed");
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); fail("seek failed"); }
    long n = std::ftell(f);
    if (n < 0 || n > (1L << 31)) { std::fclose(f); fail("bad file size"); }
    if (std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); fail("seek failed"); }
    std::string buf((size_t)n, 0);
    if (n > 0 && std::fread(&buf[0], 1, (size_t)n, f) != (size_t)n) { std::fclose(f); fail("short read"); }
    std::fclose(f);
    return parse_json(buf.data(), buf.size());
}

enum DType { DT_BF16, DT_F16, DT_F32, DT_U32, DT_U8, DT_I64, DT_I32, DT_UNKNOWN };
inline int dtype_size(int dt) {
    switch (dt) {
        case DT_BF16: case DT_F16: return 2;
        case DT_F32: case DT_U32: case DT_I32: return 4;
        case DT_I64: return 8;
        case DT_U8: return 1;
        default: return 0;
    }
}
inline int dtype_from_str(const std::string& s) {
    if (s == "BF16") return DT_BF16;
    if (s == "F16") return DT_F16;
    if (s == "F32") return DT_F32;
    if (s == "U32") return DT_U32;
    if (s == "U8") return DT_U8;
    if (s == "I64") return DT_I64;
    if (s == "I32") return DT_I32;
    return DT_UNKNOWN;
}

struct Tensor {
    std::string name;
    int dtype = DT_UNKNOWN;
    std::vector<int64_t> shape;
    const uint8_t* ptr = nullptr;  // into mmap
    uint64_t nbytes = 0;
    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return shape.empty() ? 1 : n;
    }
};

struct Mapping {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t size = 0;
    ~Mapping() {
        if (base) munmap(base, size);
        if (fd >= 0) close(fd);
    }
};

struct Store {
    std::vector<std::unique_ptr<Mapping>> maps;
    std::map<std::string, Tensor> tensors;
    int shards = 0;

    void load_shard(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "st: cannot open %s\n", path.c_str()); std::exit(1); }
        struct stat sb;
        fstat(fd, &sb);
        if (sb.st_size < 8) { std::fprintf(stderr, "st: shard %s too small\n", path.c_str()); std::exit(1); }
        auto m = std::make_unique<Mapping>();
        m->fd = fd;
        m->size = (size_t)sb.st_size;
        m->base = (uint8_t*)mmap(nullptr, m->size, PROT_READ, MAP_SHARED, fd, 0);
        if (m->base == MAP_FAILED) { std::fprintf(stderr, "st: mmap %s failed\n", path.c_str()); std::exit(1); }
        uint64_t hlen;
        std::memcpy(&hlen, m->base, 8);
        if (hlen > (uint64_t)sb.st_size - 8) {
            std::fprintf(stderr, "st: shard %s header length %llu exceeds file size\n",
                         path.c_str(), (unsigned long long)hlen);
            std::exit(1);
        }
        Json hdr = parse_json((const char*)m->base + 8, (size_t)hlen);
        for (auto& kv : hdr.o) {
            if (kv.first == "__metadata__") continue;
            auto bad = [&](const char* why) {
                std::fprintf(stderr, "st: invalid shard %s, tensor %s: %s\n",
                             path.c_str(), kv.first.c_str(), why);
                std::exit(1);
            };
            const Json* dt = kv.second.get("dtype");
            const Json* shp = kv.second.get("shape");
            const Json* off = kv.second.get("data_offsets");
            if (!dt || !shp || !off || off->a.size() != 2 ||
                off->a[0].type != Json::Num || off->a[1].type != Json::Num)
                bad("missing/invalid dtype/shape/data_offsets");
            Tensor t;
            t.name = kv.first;
            t.dtype = dtype_from_str(dt->s);
            if (t.dtype == DT_UNKNOWN) bad("unknown dtype");
            if (shp->a.size() > 16) bad("rank > 16");
            __int128 numel = 1;
            for (auto& d : shp->a) {
                // Check range BEFORE any (long long) cast: d.num >= 2^63
                // would make the cast undefined. A valid dim cannot exceed
                // the file size (dtype_size >= 1, extent <= filesize).
                if (d.type != Json::Num || d.num < 0 || d.num >= 9.223372036854776e18)
                    bad("invalid shape dim");
                long long dim = (long long)d.num;
                if (d.num != (double)dim) bad("non-integral shape dim");
                if (dim == 0) bad("zero shape dim");
                if (dim > (long long)sb.st_size) bad("shape dim exceeds file size");
                t.shape.push_back((int64_t)dim);
                // Bail before multiplying so numel can never overflow
                // __int128 (and in practice stays <= filesize).
                if (numel > (__int128)sb.st_size / dim) bad("numel exceeds file size");
                numel *= dim;
            }
            if (off->a[0].num < 0 || off->a[1].num < 0 ||
                off->a[0].num != (double)(long long)off->a[0].num ||
                off->a[1].num != (double)(long long)off->a[1].num)
                bad("invalid data_offsets");
            uint64_t lo = (uint64_t)(long long)off->a[0].num;
            uint64_t hi = (uint64_t)(long long)off->a[1].num;
            if (hi < lo) bad("data_offsets hi < lo");
            if ((__int128)(hi - lo) != numel * dtype_size(t.dtype))
                bad("byte extent != numel*dtype_size");
            if ((__int128)8 + hlen + hi > sb.st_size)
                bad("data extends past end of file");
            t.ptr = m->base + 8 + hlen + lo;
            t.nbytes = hi - lo;
            tensors[t.name] = t;
        }
        maps.push_back(std::move(m));
        shards++;
    }

    void load_dir(const std::string& dir) {
        std::vector<std::string> files;
        DIR* d = opendir(dir.c_str());
        if (!d) { std::fprintf(stderr, "st: cannot open dir %s\n", dir.c_str()); std::exit(1); }
        while (auto* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() >= 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0)
                files.push_back(dir + "/" + n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        for (auto& f : files) load_shard(f);
        std::fprintf(stderr, "st: %d shards, %zu tensors from %s\n", shards, tensors.size(), dir.c_str());
    }

    const Tensor* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    bool has(const std::string& n) const { return find(n) != nullptr; }
    const Tensor& need(const std::string& n) const {
        const Tensor* t = find(n);
        if (!t) { std::fprintf(stderr, "st: missing tensor %s\n", n.c_str()); std::exit(1); }
        return *t;
    }
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float elem_f32(const uint8_t* p, int dtype, int64_t i) {
    switch (dtype) {
        case DT_BF16: { uint16_t v; std::memcpy(&v, p + 2 * i, 2); return bf16_to_f32(v); }
        case DT_F16: { uint16_t hv; std::memcpy(&hv, p + 2 * i, 2);
            uint32_t sign = (hv >> 15) & 1, exp = (hv >> 10) & 31, frac = hv & 1023;
            float f;
            if (exp == 0) f = (float)frac * 5.9604645e-8f;
            else if (exp == 31) f = frac ? NAN : INFINITY;
            else f = (float)(frac + 1024) * std::ldexp(1.0f, (int)exp - 25);
            return sign ? -f : f; }
        case DT_F32: { float v; std::memcpy(&v, p + 4 * i, 4); return v; }
        default: return 0.0f;
    }
}

// Dequantize one row of a quantized triple (group 64 affine) into out[cap].
// Fail-closed: any shape/bit/nbytes inconsistency returns false without
// writing past out[] or reading past the tensors' byte extents.
inline bool dequant_row(const Tensor& w, const Tensor& sc, const Tensor& bi,
                        int64_t row, float* out, int64_t cap) {
    auto bad = [&](const char* why) {
        std::fprintf(stderr, "st: dequant_row %s: %s\n", w.name.c_str(), why);
        return false;
    };
    if (w.shape.size() != 2 || sc.shape.size() != 2 || bi.shape.size() != 2)
        return bad("expected rank-2 weight/scales/biases");
    if (sc.dtype != DT_BF16 || bi.dtype != DT_BF16)
        return bad("scales/biases not BF16");
    if (w.dtype != DT_U32 && w.dtype != DT_U8)
        return bad("weight dtype not U32/U8");
    if (sc.shape[0] != w.shape[0] || bi.shape[0] != w.shape[0] ||
        sc.shape[1] != bi.shape[1])
        return bad("row/group dims disagree");
    if (row < 0 || row >= w.shape[0]) return bad("row out of range");
    int64_t ngroups = sc.shape[1];
    int64_t cols = ngroups * 64;
    int64_t pw = w.shape[1];
    if (cols <= 0 || cols > cap) return bad("cols out of bounds");
    if (pw <= 0) return bad("empty packed row");
    int bits;
    const uint8_t* wrow;
    if (w.dtype == DT_U32) {
        if ((pw * 32) % cols != 0) return bad("packed width not a whole number of codes");
        bits = (int)(pw * 32 / cols);
        if (bits != 4 && bits != 8) return bad("U32 bits not in {4,8}");
        if (pw != cols * bits / 32) return bad("packed width mismatch");
        if ((uint64_t)(row + 1) * (uint64_t)pw * 4 > w.nbytes) return bad("weight row past tensor end");
        wrow = w.ptr + row * pw * 4;  // 2D tensors only (embeddings)
    } else {
        if ((pw * 8) % cols != 0) return bad("packed width not a whole number of codes");
        bits = (int)(pw * 8 / cols);
        if (bits != 4 && bits != 6 && bits != 8) return bad("U8 bits not in {4,6,8}");
        if (pw != (cols * bits + 7) / 8) return bad("packed width mismatch");
        if ((uint64_t)(row + 1) * (uint64_t)pw > w.nbytes) return bad("weight row past tensor end");
        wrow = w.ptr + row * pw;
    }
    if ((uint64_t)(row + 1) * (uint64_t)ngroups * 2 > sc.nbytes ||
        (uint64_t)(row + 1) * (uint64_t)ngroups * 2 > bi.nbytes)
        return bad("scales/biases row past tensor end");
    const uint16_t* srow = (const uint16_t*)sc.ptr + row * ngroups;
    const uint16_t* brow = (const uint16_t*)bi.ptr + row * ngroups;
    int per = (w.dtype == DT_U32) ? (32 / bits) : 0;
    for (int64_t c = 0; c < cols; c++) {
        uint32_t code;
        if (w.dtype == DT_U32) {
            uint32_t word;
            std::memcpy(&word, wrow + (c / per) * 4, 4);
            code = (word >> ((c % per) * bits)) & ((1u << bits) - 1);
        } else {
            int64_t bitpos = c * bits;
            int64_t byte = bitpos / 8;
            int off = (int)(bitpos % 8);
            uint32_t win = 0;
            for (int k = 0; k < 4 && byte + k < pw; k++) win |= (uint32_t)wrow[byte + k] << (8 * k);
            if (bits == 8) code = win & 0xFFu;
            else code = (win >> off) & ((1u << bits) - 1);
        }
        out[c] = (float)code * bf16_to_f32(srow[c / 64]) + bf16_to_f32(brow[c / 64]);
    }
    return true;
}

}  // namespace st
