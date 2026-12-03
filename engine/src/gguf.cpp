#include "gguf.hpp"
#include "gguf_index.hpp"
#include "gguf_shards.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "tensor_convert.hpp"

namespace fnx {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4};
        case T_F16: return {1, 2};
        case T_BF16: return {1, 2};
        case T_Q4_0: return {32, 18};
        case T_Q4_1: return {32, 20};
        case T_Q5_0: return {32, 22};
        case T_Q5_1: return {32, 24};
        case T_Q8_0: return {32, 34};
        case T_Q8_1: return {32, 36};
        case T_Q2_K: return {256, 84};
        case T_Q3_K: return {256, 110};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ4_NL: return {32, 18};
        case T_IQ2_XXS: return {256, 66};
        case T_IQ3_XXS: return {256, 98};
        case T_IQ3_S: return {256, 110};
        case T_IQ2_S: return {256, 82};
        case T_IQ1_M: return {256, 56};
        case T_IQ4_XS: return {256, 136};
        case T_Q2_0: return {64, 18};
        case T_I8: return {1, 1};
        case T_I32: return {1, 4};
        case T_NVFP4: return {64, 36};   // edge0_patch.py: 4 UE4M3 scales (one a 16 values), 32 bytes of e2m1 codes
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

Gguf::Gguf(const std::string& first) {
    const auto paths = scream::gguf::shard_paths(first, scream::gguf::ShardSelection::from_any);
    for (size_t i = 0; i < paths.size(); ++i) load_shard(paths[i], i == 0);
    if (const char* d = std::getenv("FNX_LATENT")) add_latent(d);   // edge0_patch.py
    convert_small_tensors();
}

// A file with routed experts in the IQ types or Strata's 2-bit type (the ISTA IQ3_S set) also keeps its dense matrices, routers,
// embeddings and projections in K-quants, IQ4_XS and BF16, which the engine does not read. Those are dequantized and written
// again as Q8_0 (F32 for the small ones), once, here; the routed experts are left as they are. A file without such experts
// (UD-Q4_K_XL, Q8_0) is not touched at all: the check below is the only difference for it.
void Gguf::convert_small_tensors() {
    bool mixed = false;
    for (const auto& kv : tensors_)
        mixed |= kv.second.type == T_IQ2_S || kv.second.type == T_IQ3_XXS || kv.second.type == T_IQ3_S || kv.second.type == T_Q2_0 ||
                 kv.second.type == T_IQ2_XXS || kv.second.type == T_IQ1_M;
    mixed |= latent_;   // edge0_patch.py: Edge0's skeleton keeps ISTA's BF16 tensors (the same bytes): converted as there
    if (!mixed) return;
    for (auto& kv : tensors_) {
        Tensor& t = kv.second;
        // the routed down experts of some layers: the same values as Q4_0 blocks (a shared expert in Q2_0, as five of the IQ2_XS
        // set's are, goes to Q8_0 below like every shared expert)
        if (t.type == T_Q2_0 && t.name.find("_exps.") != std::string::npos) {
            owned_.emplace_back();
            conv::repack_q2_0_to_q4_0(t, owned_.back());
            ++converted_;
            continue;
        }
        const uint32_t want = conv::wanted_type(t.name);
        if (want == 0xFFFFFFFFu || want == t.type) continue;
        owned_.emplace_back();
        conv::convert(t, want, owned_.back());
        ++converted_;
    }
    std::fprintf(stderr, "gguf: %d dense/small tensors converted to Q8_0/F32 at load (the file's routed experts keep their types)\n", converted_);
}

// ---- FNX_LATENT (edge0_patch.py): Edge0-145B's latent MoE (VODNIK-edge0.md). The skeleton GGUF holds every tensor but the routed
// experts and the n-gram table; these come from the folder:
//   experts.bin          layer l at l * 512 * 1935376, expert e at + e * 1935376: [gate 640 x 1008 B | up | down 1792 x 360 B |
//                        16 B: the gate, up and down output scales, 0], NVFP4 -> blk.l.lat_exps (I8 [1935376][512])
//   latent_dense_q8.bin  layer l: D [8 x 1792 rows][2560] then U [8 x 2560 rows][1792], Q8_0 -> blk.l.lat_d, blk.l.lat_u
//   labels.bin           int32 [48][512], each expert's group -> lat_labels
// and the n-gram table from FNX_LATENT_PLE (default ISTA's shard 2, the same table: VODNIK). blk.l.ffn_{gate,up,down}_exps.weight
// are added as shapes only (no file, no data): the placement code reads their sizes; the experts themselves come from lat_exps.
int Gguf::map_raw(const std::string& path, size_t want) {
    scream::gguf::Mapping mapping(path);
    if (mapping.size() != want)
        throw std::runtime_error("FNX_LATENT: " + path + " is " + std::to_string(mapping.size()) +
                                 " bytes, not the " + std::to_string(want));
    maps_.push_back(std::move(mapping));
    return (int) maps_.size() - 1;
}

void Gguf::add_latent(const std::string& dir) {
    constexpr int NLY = 48, NE = 512, ELL = 1792, FFW = 640, H = 2560, G = 8;
    constexpr size_t BLOB = 1935376, LAYER = (size_t) NE * BLOB, GU_ROW = ELL / 64 * 36, DN_ROW = FFW / 64 * 36;
    constexpr size_t DB = (size_t) G * ELL * (H / 32) * 34, UB = (size_t) G * H * (ELL / 32) * 34;
    static_assert(2 * FFW * GU_ROW + ELL * DN_ROW + 16 == BLOB, "Edge0's NVFP4 expert blob");
    latent_ = true;
    if (!tensors_.count("per_layer_token_embd.weight")) {
        const char* ple = std::getenv("FNX_LATENT_PLE");
        load_shard(ple ? ple : "/srv/llm/strata/models/iq3_s/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf", false);
    }
    auto add = [&](const std::string& name, uint32_t type, std::vector<int64_t> ne, int shard, uint64_t off, size_t bytes) {
        Tensor t;
        t.name = name;
        t.type = type;
        t.n_dims = (int) ne.size();
        for (size_t d = 0; d < ne.size(); ++d) t.ne[d] = ne[d];
        t.shard = shard;
        t.offset = off;
        t.nbytes = bytes;
        t.data = shard >= 0 ? maps_[(size_t) shard].base() + off : nullptr;
        if (!tensors_.emplace(name, t).second) throw std::runtime_error("FNX_LATENT: " + name + " is in the skeleton already");
    };
    const int se = map_raw(dir + "/experts.bin", NLY * LAYER);
    const int sd = map_raw(dir + "/latent_dense_q8.bin", NLY * (DB + UB));
    const int sl = map_raw(dir + "/labels.bin", (size_t) NLY * NE * 4);
    for (int l = 0; l < NLY; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        add(b + "lat_exps", T_I8, {(int64_t) BLOB, NE}, se, l * LAYER, LAYER);
        add(b + "lat_d", T_Q8_0, {H, G * ELL}, sd, l * (DB + UB), DB);
        add(b + "lat_u", T_Q8_0, {ELL, G * H}, sd, l * (DB + UB) + DB, UB);
        add(b + "ffn_gate_exps.weight", T_NVFP4, {ELL, FFW, NE}, -1, 0, (size_t) NE * FFW * GU_ROW);
        add(b + "ffn_up_exps.weight", T_NVFP4, {ELL, FFW, NE}, -1, 0, (size_t) NE * FFW * GU_ROW);
        add(b + "ffn_down_exps.weight", T_NVFP4, {FFW, ELL, NE}, -1, 0, (size_t) NE * ELL * DN_ROW);
    }
    add("lat_labels", T_I32, {NE, NLY}, sl, 0, (size_t) NLY * NE * 4);
    std::fprintf(stderr, "gguf: FNX_LATENT %s: Edge0's latent experts (NVFP4), D/U (Q8_0) and labels beside the skeleton\n", dir.c_str());
}

void Gguf::load_shard(const std::string& path, bool meta) {
    const auto& mapping = maps_.emplace_back(path);
#if FNX_27B
    constexpr auto arrays = scream::gguf::ArrayMetadata::integers_and_tokens;
#else
    constexpr auto arrays = scream::gguf::ArrayMetadata::integers;
#endif
    for (auto& location : scream::gguf::index_shard(mapping, meta ? &metadata_ : nullptr, arrays, type_info)) {
        Tensor tensor;
        tensor.name = std::move(location.name);
        tensor.type = location.type;
        tensor.n_dims = location.n_dims;
        std::copy_n(location.ne, 4, tensor.ne);
        tensor.data = mapping.base() + location.offset;
        tensor.nbytes = location.size;
        tensor.shard = (int) maps_.size() - 1;
        tensor.offset = location.offset;
        tensors_[tensor.name] = tensor;
    }
}

const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    if (const Tensor* p = find(name)) return *p;
    throw std::runtime_error("gguf: no tensor " + name);
}
bool Gguf::has(const std::string& key) const { return metadata_.integers.count(key) || metadata_.floats.count(key) || metadata_.integer_arrays.count(key); }
int64_t Gguf::i(const std::string& key) const {
    auto it = metadata_.integers.find(key);
    if (it == metadata_.integers.end()) throw std::runtime_error("gguf: no integer key " + key);
    return it->second;
}
double Gguf::f(const std::string& key) const {
    auto it = metadata_.floats.find(key);
    if (it == metadata_.floats.end()) throw std::runtime_error("gguf: no float key " + key);
    return it->second;
}
const std::string& Gguf::s(const std::string& key) const {
    auto it = metadata_.strings.find(key);
    if (it == metadata_.strings.end()) throw std::runtime_error("gguf: no string key " + key);
    return it->second;
}
#if FNX_27B
const std::vector<std::string>& Gguf::tokens() const {
    auto it = metadata_.string_arrays.find("tokenizer.ggml.tokens");
    if (it == metadata_.string_arrays.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second;
}
#endif

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    auto it = metadata_.integer_arrays.find(key);
    if (it == metadata_.integer_arrays.end()) throw std::runtime_error("gguf: no integer array " + key);
    return {it->second.begin(), it->second.end()};
}

// ---------------------------------------------------------------- Stager
namespace {
constexpr uint64_t PAGE = 4096;
constexpr uint64_t PIECE = 16ull << 20;   // 4 threads x 16 MiB: 3.4 GB/s from the NVMe; more of either did not read faster
constexpr int READERS = 4;
constexpr uint64_t MERGE_GAP = 1ull << 20;   // tensors closer than this in a file are read as one range
}  // namespace

Stager::Stager(const Gguf& g, std::vector<Group> groups, int consumers, int ahead) : g_(g), consumers_(consumers), ahead_(ahead) {
    if (consumers < 1 || ahead < 1) throw std::runtime_error("stager: needs a consumer and a group ahead");
    bool no_direct = false;
    for (int s = 0; s < g.shards(); ++s) {
        const int pf = ::open(g.shard_path(s).c_str(), O_RDONLY);
        if (pf < 0) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        plain_fd_.push_back(pf);
        // a file system without O_DIRECT (tmpfs) is read through the page cache: the same bytes, only slower
        const int df = ::open(g.shard_path(s).c_str(), O_RDONLY | O_DIRECT);
        if (df < 0 && errno != EINVAL) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        no_direct |= df < 0;
        direct_fd_.push_back(df);
    }
    if (no_direct) std::fprintf(stderr, "gguf: the model's file system refuses O_DIRECT: read through the page cache\n");
    groups_.resize(groups.size());
    for (size_t i = 0; i < groups.size(); ++i) {
        G& gr = groups_[i];
        gr.spec = std::move(groups[i]);
        gr.left = consumers;
        std::vector<const Tensor*> ts;
        for (const std::string& n : gr.spec.names) {
            const Tensor& t = g.t(n);
            if (t.shard < 0) {
                if (!t.data) throw std::runtime_error("stager: " + n + " is not in a file");
                gr.t[n] = t;   // converted at load: nothing to read
                gr.fixed.insert(n);
                continue;
            }
            ts.push_back(&t);
        }
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset; });
        for (const Tensor* t : ts) {
            const uint64_t a = t->offset / PAGE * PAGE, e = (t->offset + t->nbytes + PAGE - 1) / PAGE * PAGE;
            Span* last = gr.spans.empty() ? nullptr : &gr.spans.back();
            if (last && last->shard == t->shard && a <= last->off + last->len + MERGE_GAP) {
                last->len = std::max(last->len, e - last->off);
            } else {
                if (last) gr.bytes += last->len;
                gr.spans.push_back(Span{t->shard, a, e - a, 0});
                gr.spans.back().at = gr.bytes;
            }
        }
        if (!gr.spans.empty()) gr.bytes += gr.spans.back().len;
        // each tensor's copy, its data an offset into the buffer until the buffer is there (read_group)
        for (const Tensor* t : ts) {
            const Span* sp = nullptr;
            for (const Span& s : gr.spans)
                if (s.shard == t->shard && t->offset >= s.off && t->offset + t->nbytes <= s.off + s.len) sp = &s;
            if (!sp) throw std::runtime_error("stager: " + t->name + " fell outside its group's ranges");
            Tensor c = *t;
            c.data = (const uint8_t*) (uintptr_t) (sp->at + (t->offset - sp->off));
            gr.t[t->name] = c;
        }
        buf_bytes_ = std::max(buf_bytes_, gr.bytes);
    }
    reader_ = std::thread([this] { run(); });
}

Stager::~Stager() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = "stager: closed";
    }
    cv_.notify_all();
    reader_.join();
    for (G& gr : groups_) std::free(gr.buf);
    for (uint8_t* b : free_) std::free(b);
    for (int fd : plain_fd_) ::close(fd);
    for (int fd : direct_fd_)
        if (fd >= 0) ::close(fd);
}

void Stager::run() {
    for (G& gr : groups_) {
        uint8_t* buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return held_ < ahead_ || !error_.empty(); });
            if (!error_.empty()) return;
            ++held_;
            if (!free_.empty()) buf = free_.back(), free_.pop_back();
        }
        try {
            if (!buf) {
                void* p = nullptr;
                if (posix_memalign(&p, PAGE, std::max(buf_bytes_, PAGE)))
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
                buf = (uint8_t*) p;
            }
            gr.buf = buf;
            read_group(gr);
        } catch (const std::exception& e) {
            abort(e.what());
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gr.ready = true;
        }
        cv_.notify_all();
    }
}

// the group's ranges in PIECE-sized pieces, READERS threads taking the next piece: one wholly in the page cache read
// through it (no disk), any other past it, so a cold model does not also fill the page cache (the loader keeps its
// own copies; Q8_0's file and copies together do not fit in RAM)
void Stager::read_group(G& gr) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Piece { const Span* s; uint64_t k; };
    std::vector<Piece> pieces;
    for (const Span& s : gr.spans)
        for (uint64_t k = 0; k < s.len; k += PIECE) pieces.push_back(Piece{&s, k});
    std::atomic<size_t> next{0};
    std::vector<std::string> errs(READERS);
    std::vector<std::thread> th;
    for (int r = 0; r < READERS; ++r)
        th.emplace_back([&, r] {
            std::vector<unsigned char> inc(PIECE / PAGE);
            try {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Span& s = *pieces[i].s;
                    const uint64_t fo = s.off + pieces[i].k, n = std::min(PIECE, s.len - pieces[i].k);
                    const uint64_t file = g_.shard_size(s.shard), valid = std::min(n, file - fo);   // the span's last page may pass the end
                    if (mincore((void*) (g_.shard_base(s.shard) + fo), valid, inc.data()) != 0)
                        throw std::runtime_error(std::string("stager: mincore: ") + std::strerror(errno));
                    bool cached = gr.spec.cached;
                    if (!cached) {
                        cached = true;
                        for (uint64_t p = 0; p < (valid + PAGE - 1) / PAGE; ++p) cached &= inc[p] & 1;
                    }
                    const int fd = cached || direct_fd_[(size_t) s.shard] < 0 ? plain_fd_[(size_t) s.shard] : direct_fd_[(size_t) s.shard];
                    uint8_t* dst = gr.buf + s.at + pieces[i].k;
                    uint64_t got = 0;
                    while (got < valid) {
                        // O_DIRECT reads whole pages: the last piece of a file asks past its end and gets what is there
                        const ssize_t k = ::pread(fd, dst + got, (size_t) (n - got), (off_t) (fo + got));
                        if (k < 0 && errno == EINTR) continue;
                        if (k <= 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(fo + got) + ": " +
                                                     (k < 0 ? std::strerror(errno) : "end of file"));
                        got += (uint64_t) k;
                    }
                    (cached ? cache_bytes_ : disk_bytes_) += valid;
                }
            } catch (const std::exception& e) {
                errs[(size_t) r] = e.what();
                next = pieces.size();
            }
        });
    for (auto& t : th) t.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    for (auto& [name, t] : gr.t)
        if (!gr.fixed.count(name)) t.data = gr.buf + (uintptr_t) t.data;
    read_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const Tensor& Stager::t(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    const auto it = gr.t.find(name);
    if (it == gr.t.end()) throw std::runtime_error("stager: " + name + " is not in group " + std::to_string(group));
    return it->second;
}

void Stager::done(int group) {
    G& gr = groups_.at((size_t) group);
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
        if (!error_.empty()) return;   // ending anyway: the buffers are freed by the destructor
        if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " given back twice");
        if (--gr.left) return;
        free_.push_back(gr.buf);
        gr.buf = nullptr;
        --held_;
    }
    cv_.notify_all();
}

void Stager::abort(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why;
    }
    cv_.notify_all();
}

}  // namespace fnx
