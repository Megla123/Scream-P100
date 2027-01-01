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
    Json value() {
        ws();
        Json j;
        if (p >= end) return j;
        if (*p == '{') {
            j.type = Json::Obj; p++;
            ws();
            if (p < end && *p == '}') { p++; return j; }
            while (true) {
                ws();
                Json k = value();
                ws();
                if (p < end && *p == ':') p++;
                Json v = value();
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
                j.a.push_back(value());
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
        } else if (!std::strncmp(p, "true", 4)) {
            j.type = Json::Bool; j.b = true; p += 4;
        } else if (!std::strncmp(p, "false", 5)) {
            j.type = Json::Bool; j.b = false; p += 5;
        } else if (!std::strncmp(p, "null", 4)) {
            p += 4;
        } else {
            j.type = Json::Num;
            j.num = std::strtod(p, (char**)&p);
        }
        return j;
    }
};

inline Json parse_json(const char* data, size_t n) {
    Parser ps{data, data + n};
    return ps.value();
}
inline Json parse_json_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return Json();
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string buf((size_t)n, 0);
    if (n > 0 && std::fread(&buf[0], 1, (size_t)n, f) != (size_t)n) { std::fclose(f); return Json(); }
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
        auto m = std::make_unique<Mapping>();
        m->fd = fd;
        m->size = (size_t)sb.st_size;
        m->base = (uint8_t*)mmap(nullptr, m->size, PROT_READ, MAP_SHARED, fd, 0);
        if (m->base == MAP_FAILED) { std::fprintf(stderr, "st: mmap %s failed\n", path.c_str()); std::exit(1); }
        uint64_t hlen;
        std::memcpy(&hlen, m->base, 8);
        Json hdr = parse_json((const char*)m->base + 8, (size_t)hlen);
        for (auto& kv : hdr.o) {
            if (kv.first == "__metadata__") continue;
            const Json* dt = kv.second.get("dtype");
            const Json* shp = kv.second.get("shape");
            const Json* off = kv.second.get("data_offsets");
            if (!dt || !shp || !off || off->a.size() != 2) continue;
            Tensor t;
            t.name = kv.first;
            t.dtype = dtype_from_str(dt->s);
            for (auto& d : shp->a) t.shape.push_back(d.i64());
            uint64_t lo = (uint64_t)off->a[0].num, hi = (uint64_t)off->a[1].num;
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
            if (n.size() > 11 && n.compare(n.size() - 11, 11, ".safetensors") == 0)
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

// Dequantize one row of a quantized triple (group 64 affine) into out[].
inline void dequant_row(const Tensor& w, const Tensor& sc, const Tensor& bi,
                        int64_t row, float* out) {
    int64_t cols = sc.shape.back() * 64;
    int64_t pw = w.shape.back();
    int bits;
    const uint8_t* wrow;
    if (w.dtype == DT_U32) {
        bits = (int)(pw * 32 / cols);
        wrow = w.ptr + row * pw * 4;  // 2D tensors only (embeddings)
    } else {
        bits = (int)(pw * 8 / cols);
        wrow = w.ptr + row * pw;
    }
    const uint16_t* srow = (const uint16_t*)sc.ptr + row * (sc.numel() / sc.shape[0]);
    const uint16_t* brow = (const uint16_t*)bi.ptr + row * (bi.numel() / bi.shape[0]);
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
            code = (win >> off) & ((1u << bits) - 1);
        }
        size_t g = (size_t)(c / 64);
        out[c] = (float)code * bf16_to_f32(srow[g]) + bf16_to_f32(brow[g]);
    }
}

}  // namespace st
